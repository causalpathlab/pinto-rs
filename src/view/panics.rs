//! Panics a chart fit catches: their text becomes the chart's answer, and
//! once the viewer has its screen they are kept off it. The screen's panic
//! hook (ratatui's, legume-tui's) restores the terminal on any panic, even
//! one caught, so a fit that panics would take the screen down while the
//! viewer goes on; [`quiet_while_caught`] stops that for a panic on a
//! thread inside [`caught`] or on a thread of the fit pool
//! ([`crate::view::fit_pool`]), where the fits' parallel work runs, and
//! every other panic (the screen's, the global pool's) still reaches the
//! hook.

use crate::view::fit_pool::on_fit_pool_thread;
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, PanicHookInfo};

thread_local! {
    /// How many [`caught`] calls this thread is inside.
    static CATCHING: Cell<u32> = const { Cell::new(0) };
}

/// `f`'s value, or the text it panicked with.
pub fn caught<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    CATCHING.with(|c| c.set(c.get() + 1));
    let out = std::panic::catch_unwind(AssertUnwindSafe(f));
    CATCHING.with(|c| c.set(c.get() - 1));
    out.map_err(|payload| legume_tui::work::panic_text(payload.as_ref()).to_string())
}

/// Whether a panic on this thread now is a fit's: this thread is inside
/// [`caught`], or is one of the fit pool's, whose work a caught fit hands
/// back to it.
fn caught_here() -> bool {
    CATCHING.with(Cell::get) > 0 || on_fit_pool_thread()
}

/// A panic hook, as the process holds one.
type Hook = Box<dyn Fn(&PanicHookInfo<'_>) + Send + Sync + 'static>;

/// A hook that hands every panic to `previous` but those [`caught`]
/// catches, which its caller reports.
fn quiet_hook(previous: Hook) -> Hook {
    Box::new(move |info| {
        if !caught_here() {
            previous(info);
        }
    })
}

/// While a screen is up, the panics [`caught`] catches kept from its panic
/// hook; dropped when the screen goes, it puts that hook back.
#[must_use = "the hook is quiet only while this is kept"]
pub struct QuietWhileCaught {
    previous: std::sync::Arc<Hook>,
}

impl Drop for QuietWhileCaught {
    fn drop(&mut self) {
        // the hook cannot be taken or set while this thread panics (it
        // would abort); a screen going down by a panic leaves it as it is
        if std::thread::panicking() {
            return;
        }
        let previous = self.previous.clone();
        drop(std::panic::take_hook());
        std::panic::set_hook(Box::new(move |info| previous(info)));
    }
}

/// Keep the panics [`caught`] catches from the panic hook set now (the
/// screen's) until the guard returned is dropped: called when a screen
/// comes up, after it sets its hook, so this one is outermost.
pub fn quiet_while_caught() -> QuietWhileCaught {
    let previous: std::sync::Arc<Hook> = std::sync::Arc::new(std::panic::take_hook());
    let inner = previous.clone();
    std::panic::set_hook(quiet_hook(Box::new(move |info| inner(info))));
    QuietWhileCaught { previous }
}

#[cfg(test)]
mod tests {
    use super::{caught, quiet_hook, quiet_while_caught};
    use std::sync::{Arc, Mutex};

    /// The process has one panic hook: these tests set it one at a time.
    static HOOK: Mutex<()> = Mutex::new(());

    /// The names of the threads whose panics reach a hook, recorded.
    type Reached = Arc<Mutex<Vec<String>>>;

    /// A hook that records the panicking thread's name in `reached`, then
    /// hands the panic to `next`, when there is one.
    fn recording(reached: &Reached, next: Option<super::Hook>) -> super::Hook {
        let seen = reached.clone();
        Box::new(move |info| {
            let name = std::thread::current().name().unwrap_or("").to_string();
            seen.lock().unwrap().push(name);
            if let Some(next) = &next {
                next(info);
            }
        })
    }

    /// Run `f` on a thread named `name`; whether it panicked.
    fn on_thread(name: &str, f: impl FnOnce() + Send + 'static) -> bool {
        std::thread::Builder::new()
            .name(name.into())
            .spawn(f)
            .unwrap()
            .join()
            .is_err()
    }

    #[test]
    fn a_panic_in_the_fit_pool_is_quiet_and_one_in_the_global_pool_is_not() {
        use crate::view::fit_pool::{on_fit_pool, on_fit_pool_thread};
        use rayon::prelude::*;
        let _one = HOOK.lock().unwrap_or_else(|e| e.into_inner());
        // which pool each panic reaching the hook was on
        let pools: Arc<Mutex<Vec<&'static str>>> = Arc::default();
        let seen = pools.clone();
        let screens = std::panic::take_hook();
        std::panic::set_hook(quiet_hook(Box::new(move |_| {
            let pool = match (on_fit_pool_thread(), rayon::current_thread_index()) {
                (true, _) => "fit",
                (false, Some(_)) => "global",
                (false, None) => "none",
            };
            seen.lock().unwrap().push(pool);
        })));
        // a fit holds the fit pool while the global pool's work panics
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let fit = std::thread::spawn(move || {
            caught(move || {
                on_fit_pool(move || {
                    started_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    (0..64).into_par_iter().for_each(|i| {
                        if i == 33 {
                            panic!("a scope with no tissue")
                        }
                    })
                })
            })
        });
        started_rx.recv().unwrap();
        let global = std::panic::catch_unwind(|| {
            (0..64).into_par_iter().for_each(|i| {
                if i == 17 {
                    panic!("a bug in the screen's own drawing")
                }
            })
        });
        release_tx.send(()).unwrap();
        let fit = fit.join().unwrap();
        std::panic::set_hook(screens);
        assert!(global.is_err());
        assert!(fit.is_err_and(|why| why.contains("no tissue")));
        let pools = pools.lock().unwrap();
        assert!(
            !pools.contains(&"fit"),
            "a fit pool thread's panic reached the screen's hook: {pools:?}"
        );
        assert!(
            pools.contains(&"global"),
            "a global pool panic during a fit must reach the screen's hook: {pools:?}"
        );
    }

    #[test]
    fn quieting_again_after_another_screens_hook_keeps_caught_panics_off_both() {
        let _one = HOOK.lock().unwrap_or_else(|e| e.into_inner());
        let (first, second): (Reached, Reached) = (Arc::default(), Arc::default());
        let screens = std::panic::take_hook();
        // one screen's hook, quieted (twice: harmless), then another
        // screen's hook set on top, which hands panics on to the first
        std::panic::set_hook(recording(&first, None));
        let quiet = quiet_while_caught();
        let twice = quiet_while_caught();
        let below = std::panic::take_hook();
        std::panic::set_hook(recording(&second, Some(below)));
        let again = quiet_while_caught();
        let fit = std::thread::Builder::new()
            .name("fit-again-in-test".into())
            .spawn(|| caught(|| -> u8 { panic!("no tissue") }))
            .unwrap()
            .join()
            .unwrap();
        let other = on_thread("other-again-in-test", || panic!("a bug"));
        // the screens gone, last up first
        drop(again);
        drop(twice);
        drop(quiet);
        std::panic::set_hook(screens);
        assert_eq!(fit, Err("no tissue".into()));
        assert!(other);
        for (which, reached) in [("first", &first), ("second", &second)] {
            let reached = reached.lock().unwrap();
            assert!(
                !reached.iter().any(|n| n == "fit-again-in-test"),
                "a caught panic reached the {which} screen's hook"
            );
            assert!(
                reached.iter().any(|n| n == "other-again-in-test"),
                "a panic not caught must reach the {which} screen's hook"
            );
        }
    }

    #[test]
    fn a_screen_that_goes_down_by_a_panic_unwinds_and_does_not_abort() {
        // the screen's own thread panics while the guard is held: dropping
        // the guard during that unwinding must not touch the hook (taking
        // or setting it there aborts the process, and this test with it)
        let _one = HOOK.lock().unwrap_or_else(|e| e.into_inner());
        let reached: Reached = Arc::default();
        let screens = std::panic::take_hook();
        std::panic::set_hook(recording(&reached, None));
        let down = std::thread::Builder::new()
            .name("screen-down-in-test".into())
            .spawn(|| {
                let _quiet = quiet_while_caught();
                panic!("the screen's own bug");
            })
            .unwrap()
            .join();
        std::panic::set_hook(screens);
        assert!(down.is_err(), "the screen's panic unwound to its join");
        assert!(
            reached
                .lock()
                .unwrap()
                .iter()
                .any(|n| n == "screen-down-in-test"),
            "the screen's panic reached its hook"
        );
    }

    #[test]
    fn a_screen_gone_puts_its_hook_back_and_quiets_nothing() {
        let _one = HOOK.lock().unwrap_or_else(|e| e.into_inner());
        let reached: Reached = Arc::default();
        let screens = std::panic::take_hook();
        std::panic::set_hook(recording(&reached, None));
        let caught_on = |name: &'static str| {
            std::thread::Builder::new()
                .name(name.into())
                .spawn(|| caught(|| -> u8 { panic!("no tissue") }))
                .unwrap()
                .join()
                .unwrap()
        };
        // a screen up and gone, then another: one quiet layer at a time
        let quiet = quiet_while_caught();
        caught_on("while-up-in-test").unwrap_err();
        drop(quiet);
        caught_on("after-gone-in-test").unwrap_err();
        let again = quiet_while_caught();
        caught_on("up-again-in-test").unwrap_err();
        drop(again);
        std::panic::set_hook(screens);
        let reached = reached.lock().unwrap();
        let reached_by = |name: &str| reached.iter().any(|n| n == name);
        assert!(
            !reached_by("while-up-in-test"),
            "quiet while the screen is up"
        );
        assert!(
            reached_by("after-gone-in-test"),
            "with the screen gone, a panic reaches the hook put back"
        );
        assert!(
            !reached_by("up-again-in-test"),
            "quiet again with a screen up"
        );
    }

    #[test]
    fn a_value_passes_through_and_a_formatted_panic_gives_its_text() {
        assert_eq!(caught(|| 3), Ok(3));
        let n = 7;
        assert_eq!(
            caught(|| -> u8 { panic!("scope {n} failed") }),
            Err("scope 7 failed".into())
        );
    }
}
