//! Colours: pinto's two map themes, drawn with legume-tui's, and the
//! palette, ramps and sRGB tables they share with the other viewers.

pub use legume_tui::map::colour::{encode, to_linear, viridis, Ramp, Srgb as Rgb};
use legume_tui::map::theme::Theme as Page;

/// `#rrggbb`.
pub fn hex([r, g, b]: Rgb) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

/// `#rrggbb` (the `#` optional) as a colour; `None` when it is not one.
pub fn parse_hex(s: &str) -> Option<Rgb> {
    let s = s.trim();
    let h = s.strip_prefix('#').unwrap_or(s);
    if h.len() != 6 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok();
    Some([byte(0)?, byte(2)?, byte(4)?])
}

/// The map's colours on a dark or a light background.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Theme {
    Dark,
    Light,
}

impl Theme {
    /// legume-tui's page for this theme.
    pub fn page(self) -> &'static Page {
        match self {
            Theme::Dark => &Page::DARK,
            Theme::Light => &Page::LIGHT,
        }
    }

    /// The other one, for the theme key.
    pub fn other(self) -> Theme {
        match self {
            Theme::Dark => Theme::Light,
            Theme::Light => Theme::Dark,
        }
    }

    pub fn background(self) -> Rgb {
        self.page().background
    }

    /// Cells outside the focused communities: visible as tissue, not as
    /// colour.
    pub fn dimmed(self) -> Rgb {
        self.page().dimmed
    }

    /// The page's text, near black or near white: links between two
    /// groups, which no group's colour may stand for.
    pub fn text(self) -> Rgb {
        self.page().text
    }

    /// Cells with no community.
    pub fn no_community(self) -> Rgb {
        self.page().no_group
    }

    /// Scale bar fill and the outline that keeps it readable over cells.
    pub fn bar(self) -> (Rgb, Rgb) {
        self.page().bar
    }

    /// `k` distinct colours: golden-angle hues in OKLCH at a few lightness
    /// steps, so neighbouring ids never share a hue or a lightness.
    pub fn palette(self, k: usize) -> Vec<Rgb> {
        self.page().palette.srgb_all(k)
    }

    /// Ramp for one community's propensity: low values fade into the page.
    pub fn magma(self) -> &'static Ramp {
        self.page().magma()
    }

    /// Ramp for feature levels: from the dimmed tissue grey at zero, so
    /// cells without the feature still show the tissue.
    pub fn expression(self) -> &'static Ramp {
        self.page().levels()
    }

    /// The theme for a background colour: light when its luminance is above
    /// middle grey (18% in linear light).
    pub fn for_background(bg: Rgb) -> Theme {
        if Page::for_background(bg).is_dark() {
            Theme::Dark
        } else {
            Theme::Light
        }
    }
}

/// A two-colour ramp for responders on white: blue below the middle and
/// red above, each deepening from a pale tint at the middle, blended in
/// OKLab. No grey and never white, so no responder looks like a cell
/// without a value.
pub fn responder_ramp() -> &'static Ramp {
    static RAMP: std::sync::LazyLock<Ramp> = std::sync::LazyLock::new(|| {
        use legume_tui::map::colour::{oklab, oklch};
        // two colours: from a pale tint at the middle, blue deepening below
        // and red above, each blended in OKLab; no grey, no white
        let pale_red = oklab(oklch(0.93, 0.04, 20.));
        let red = oklab(oklch(0.45, 0.17, 27.));
        let pale_blue = oklab(oklch(0.93, 0.04, 250.));
        let blue = oklab(oklch(0.45, 0.15, 258.));
        Ramp::from_fn(move |t| {
            let x = 2. * t.clamp(0., 1.) - 1.;
            let (from, to) = if x < 0. {
                (pale_blue, blue)
            } else {
                (pale_red, red)
            };
            let a = x.abs();
            let [l, p, q] = [0, 1, 2].map(|k| from[k] + (to[k] - from[k]) * a);
            oklch(l, p.hypot(q), q.atan2(p).to_degrees())
        })
    });
    &RAMP
}

/// A diverging ramp for signed values: blue below the middle, near-white
/// at it, red above, equally light at equal distances (legume-tui's
/// `diverging_lin`).
pub fn diverging_ramp() -> &'static Ramp {
    static RAMP: std::sync::LazyLock<Ramp> = std::sync::LazyLock::new(|| {
        Ramp::from_fn(|t| legume_tui::map::colour::diverging_lin(2.0 * t - 1.0))
    });
    &RAMP
}
