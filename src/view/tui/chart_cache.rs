//! What the lra layer keeps of the charts it fits off the screen's thread,
//! one [`ChartFits`] per kind of chart: whole responses by propensity by
//! what they were fitted for, and the response by dose's panels by scope.
//!
//! One job runs at a time, fitting exactly the keys the chart on screen
//! lacks that are neither kept nor fitting; its answers are kept by key
//! whether or not their chart is still on screen, so stepping back draws
//! at once, and a key is never fitted twice. A failure, a panic included,
//! is an answer like any other: kept, and not fitted again until the layer
//! lets go of what it keeps.

use crate::view::panics::caught;
use legume_tui::work::Pending;
use std::time::{Duration, Instant};

/// How long a chart stays under the map before its fit starts: stepping
/// through charts, pairs or settings starts none.
pub(super) const FIT_AFTER: Duration = Duration::from_millis(400);

/// A job's answers, one per key it was started for, in their order.
pub(super) type Answers<V> = Vec<Result<V, String>>;

/// A kind of chart's answers kept by key, the least recently used let go
/// past `cap` (never one the chart on screen needs), and the one job
/// fitting.
pub(super) struct ChartFits<K, V> {
    /// Least recently used first.
    kept: Vec<(K, Result<V, String>)>,
    cap: usize,
    running: Option<Running<K, V>>,
    /// Counts [`ChartFits::forget`]s: a job started before the last one
    /// read what no longer holds, and its answers are dropped.
    generation: u64,
}

/// The job fitting: the keys it fits, what it fits (for the status), the
/// generation it was started in, and its answers to come.
struct Running<K, V> {
    keys: Vec<K>,
    what: String,
    generation: u64,
    answers: Pending<Answers<V>>,
}

impl<K: Clone + PartialEq, V: Send + 'static> ChartFits<K, V> {
    pub fn new(cap: usize) -> Self {
        Self {
            kept: Vec::new(),
            cap: cap.max(1),
            running: None,
            generation: 0,
        }
    }

    /// The answer kept for `key`, now the most recently used.
    pub fn get(&mut self, key: &K) -> Option<&Result<V, String>> {
        let at = self.kept.iter().position(|(k, _)| k == key)?;
        let entry = self.kept.remove(at);
        self.kept.push(entry);
        self.kept.last().map(|(_, answer)| answer)
    }

    /// The keys of `needed` neither kept nor fitting now (a job of an
    /// earlier generation fits nothing that will be kept), in their order.
    pub fn missing(&self, needed: &[K]) -> Vec<K> {
        let fitting = |k: &K| {
            self.running
                .as_ref()
                .is_some_and(|r| r.generation == self.generation && r.keys.contains(k))
        };
        needed
            .iter()
            .filter(|k| !self.kept.iter().any(|(kept, _)| kept == *k) && !fitting(k))
            .cloned()
            .collect()
    }

    /// Whether a job is fitting, kept or not.
    pub fn busy(&self) -> bool {
        self.running.is_some()
    }

    /// What the job running fits, as its start named it, when it was
    /// started since the last [`ChartFits::forget`]; a job from before it
    /// still runs to its end ([`ChartFits::busy`]) and fits nothing kept.
    pub fn fitting(&self) -> Option<&str> {
        self.running
            .as_ref()
            .filter(|r| r.generation == self.generation)
            .map(|r| r.what.as_str())
    }

    /// `job` started on a thread of its own for exactly `keys`, `what` it
    /// fits named for the status, when no job runs and there are keys;
    /// whether it started. A job that panics, or whose thread is gone,
    /// answers every key with why.
    pub fn start(
        &mut self,
        keys: Vec<K>,
        what: &str,
        job: impl FnOnce() -> Answers<V> + Send + 'static,
    ) -> bool {
        if self.running.is_some() || keys.is_empty() {
            return false;
        }
        let answers =
            Pending::spawn(move || caught(job).map_err(|why| format!("the fit stopped: {why}")));
        self.running = Some(Running {
            keys,
            what: what.to_string(),
            generation: self.generation,
            answers,
        });
        true
    }

    /// Keep the job's answers if they came, each by its key (none when the
    /// job was started before a forget); whether the job ended.
    pub fn poll(&mut self) -> bool {
        let Some(answered) = self
            .running
            .as_mut()
            .and_then(|r| r.answers.try_take("the fit stopped"))
        else {
            return false;
        };
        let Running {
            keys, generation, ..
        } = self.running.take().expect("polled");
        if generation != self.generation {
            return true;
        }
        let mut answers = match answered {
            Ok(answers) => answers,
            Err(why) => keys.iter().map(|_| Err(why.clone())).collect(),
        }
        .into_iter();
        for key in &keys {
            let answer = answers
                .next()
                .unwrap_or_else(|| Err("the fit gave no answer".into()));
            self.kept.retain(|(k, _)| k != key);
            self.kept.push((key.clone(), answer));
        }
        true
    }

    /// The least recently used answers past the cap let go, none of
    /// `needed` (the chart on screen's).
    pub fn let_go_past_cap(&mut self, needed: &[K]) {
        let mut over = self.kept.len().saturating_sub(self.cap);
        self.kept.retain(|(k, _)| {
            let go = over > 0 && !needed.contains(k);
            over -= usize::from(go);
            !go
        });
    }

    /// Let go of every answer kept, and of those of the job fitting: it
    /// read what no longer holds. Its thread runs on to the end (a thread
    /// is not stopped), and no job starts before it ends.
    pub fn forget(&mut self) {
        self.kept.clear();
        self.generation += 1;
    }
}

/// The chart asked for under the map, and since when: due to fit once it
/// has stayed [`FIT_AFTER`], so charts passed through fit nothing.
pub(super) struct Dwell<T> {
    asked: Option<(T, Instant, bool)>,
}

impl<T> Default for Dwell<T> {
    fn default() -> Self {
        Self { asked: None }
    }
}

impl<T: PartialEq> Dwell<T> {
    /// `what` asked for at `now`: whether it has stayed asked for long
    /// enough to fit; another than the last starts the dwell anew.
    pub fn due(&mut self, what: T, now: Instant) -> bool {
        match &mut self.asked {
            Some((asked, since, due)) if *asked == what => {
                *due |= now.duration_since(*since) >= FIT_AFTER;
                *due
            }
            _ => {
                self.asked = Some((what, now, false));
                false
            }
        }
    }

    /// Whether a chart asked for has stayed its dwell at `now` without its
    /// fit being due yet: the screen is drawn again then, though no key is
    /// pressed, so the fit starts.
    pub fn ended_unseen(&self, now: Instant) -> bool {
        self.asked
            .as_ref()
            .is_some_and(|(_, since, due)| !due && now.duration_since(*since) >= FIT_AFTER)
    }

    /// Nothing asked for: the chart left the map.
    pub fn clear(&mut self) {
        self.asked = None;
    }

    /// Whether a chart is asked for.
    pub fn is_set(&self) -> bool {
        self.asked.is_some()
    }

    /// The dwell kept only while the chart asked for is still `now`'s.
    pub fn keep_only(&mut self, now: Option<&T>) {
        let same = matches!((&self.asked, now), (Some((asked, _, _)), Some(now)) if asked == now);
        if !same {
            self.asked = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Answers, ChartFits, Dwell, FIT_AFTER};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::{Duration, Instant};

    /// Poll `c` until its job ends, or ten seconds.
    fn answered(c: &mut ChartFits<u32, u32>) {
        let started = Instant::now();
        while !c.poll() {
            assert!(started.elapsed() < Duration::from_secs(10), "no answer");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A job that counts each key it fits in `fits`, waits for `go`, and
    /// answers each key times ten.
    fn job(
        keys: &[u32],
        fits: &Arc<Mutex<Vec<u32>>>,
        go: Option<mpsc::Receiver<()>>,
    ) -> impl FnOnce() -> Answers<u32> + Send + 'static {
        let (keys, fits) = (keys.to_vec(), fits.clone());
        move || {
            fits.lock().unwrap().extend(&keys);
            if let Some(go) = go {
                go.recv().ok();
            }
            keys.iter().map(|k| Ok(k * 10)).collect()
        }
    }

    #[test]
    fn one_job_at_a_time_fits_exactly_what_is_missing() {
        let fits = Arc::default();
        let mut c: ChartFits<u32, u32> = ChartFits::new(64);
        let (tx, rx) = mpsc::channel();
        assert!(c.start(vec![1, 2], "pair 1", job(&[1, 2], &fits, Some(rx))));
        // a second job while one runs does not start
        assert!(!c.start(vec![3], "pair 3", job(&[3], &fits, None)));
        // the keys fitting are not missing; the others are
        assert_eq!(c.missing(&[1, 2, 3]), vec![3]);
        tx.send(()).unwrap();
        answered(&mut c);
        assert_eq!(c.get(&1), Some(&Ok(10)));
        assert_eq!(c.missing(&[1, 2, 3]), vec![3]);
        assert!(c.start(vec![3], "pair 3", job(&[3], &fits, None)));
        answered(&mut c);
        assert_eq!(c.get(&3), Some(&Ok(30)));
        assert_eq!(*fits.lock().unwrap(), vec![1, 2, 3], "each key fitted once");
    }

    #[test]
    fn answers_for_a_chart_left_are_kept_and_drawn_again_at_once() {
        let fits = Arc::default();
        let mut c: ChartFits<u32, u32> = ChartFits::new(64);
        // pair 1 fitted; the cursor moves on to pair 2
        c.start(vec![1], "pair 1", job(&[1], &fits, None));
        answered(&mut c);
        c.start(vec![2], "pair 2", job(&[2], &fits, None));
        answered(&mut c);
        // back to pair 1: kept, nothing to fit
        assert!(c.missing(&[1]).is_empty());
        assert_eq!(c.get(&1), Some(&Ok(10)));
    }

    #[test]
    fn the_chart_on_screen_is_never_let_go_and_use_keeps_an_answer() {
        let fits = Arc::default();
        let mut c: ChartFits<u32, u32> = ChartFits::new(2);
        for k in 1..=3 {
            c.start(vec![k], "pair", job(&[k], &fits, None));
            answered(&mut c);
        }
        // 1 is used last, so 2 is the least recently used
        c.get(&1);
        c.let_go_past_cap(&[]);
        assert!(c.get(&2).is_none() && c.get(&1).is_some() && c.get(&3).is_some());
        // a chart of more keys than the cap keeps them all
        let screen: Vec<u32> = (10..15).collect();
        c.start(screen.clone(), "pair", job(&screen, &fits, None));
        answered(&mut c);
        c.let_go_past_cap(&screen);
        assert!(screen.iter().all(|k| c.get(k).is_some()));
    }

    #[test]
    fn a_failure_is_kept_and_not_fitted_again_until_forgotten() {
        let mut c: ChartFits<u32, u32> = ChartFits::new(8);
        let tries = Arc::new(AtomicUsize::new(0));
        let failing = |tries: &Arc<AtomicUsize>| {
            let tries = tries.clone();
            move || -> Answers<u32> {
                tries.fetch_add(1, Ordering::SeqCst);
                panic!("no tissue")
            }
        };
        c.start(vec![1, 2], "pair 1", failing(&tries));
        answered(&mut c);
        for k in [1, 2] {
            let Some(Err(why)) = c.get(&k) else {
                panic!("{k}: no failure kept")
            };
            assert!(why.contains("no tissue"), "{why}");
        }
        // asked again (a redraw): nothing missing, nothing started
        assert!(c.missing(&[1, 2]).is_empty());
        assert_eq!(tries.load(Ordering::SeqCst), 1);
        // the layer let go: asked again, it fits again
        c.forget();
        assert_eq!(c.missing(&[1, 2]), vec![1, 2]);
    }

    #[test]
    fn answers_of_a_job_started_before_forgetting_are_not_kept() {
        // what the job fits was read before the layer let go (another
        // table, cell types): its answers would be stale
        let fits = Arc::default();
        let mut c: ChartFits<u32, u32> = ChartFits::new(8);
        let (tx, rx) = mpsc::channel();
        c.start(vec![1], "pair 1", job(&[1], &fits, Some(rx)));
        c.forget();
        assert!(c.busy(), "the job goes on: a thread is not stopped");
        assert_eq!(c.fitting(), None, "nothing it fits will be kept");
        // asked for again: missing, to fit anew once the old job ends
        assert_eq!(c.missing(&[1]), vec![1]);
        assert!(!c.start(vec![1], "pair 1", job(&[1], &fits, None)));
        tx.send(()).unwrap();
        answered(&mut c);
        assert!(c.get(&1).is_none(), "the old job's answers are dropped");
        assert!(!c.busy());
        assert!(c.start(vec![1], "pair 1", job(&[1], &fits, None)));
        answered(&mut c);
        assert_eq!(c.get(&1), Some(&Ok(10)));
        assert_eq!(*fits.lock().unwrap(), vec![1, 1]);
    }

    #[test]
    fn a_chart_is_due_only_once_it_has_stayed_asked() {
        let t0 = std::time::Instant::now();
        let after = |ms| t0 + Duration::from_millis(ms);
        let mut d: Dwell<&str> = Dwell::default();
        // passing through: each asked for less than the dwell
        assert!(!d.due("A", after(0)));
        assert!(!d.due("B", after(200)));
        assert!(!d.due("C", after(500)));
        assert!(!d.ended_unseen(after(600)), "C's dwell has not ended");
        // staying: the screen is told once the dwell ends, and the chart is
        // due once the dwell has passed since it was first asked
        let end = 500 + FIT_AFTER.as_millis() as u64;
        assert!(d.ended_unseen(after(end)));
        assert!(!d.due("C", after(end - 1)));
        assert!(d.due("C", after(end)));
        assert!(!d.ended_unseen(after(10_000)), "nothing to tell once due");
        // asked again, the same: still due; another: the dwell anew
        assert!(d.due("C", after(10_000)));
        assert!(!d.due("D", after(10_001)));
        d.clear();
        assert!(!d.ended_unseen(after(20_000)));
    }

    #[test]
    fn a_job_answers_off_the_callers_thread() {
        // the job waits for the caller to say go: started on the caller's
        // thread it would answer before `start` returns
        let mut c: ChartFits<u32, u32> = ChartFits::new(8);
        let (tx, rx) = mpsc::channel::<()>();
        c.start(vec![1], "pair 1", move || {
            rx.recv_timeout(Duration::from_secs(5)).ok();
            vec![Ok(7)]
        });
        assert!(!c.poll(), "answered before the caller went on");
        tx.send(()).unwrap();
        answered(&mut c);
        assert_eq!(c.get(&1), Some(&Ok(7)));
    }
}
