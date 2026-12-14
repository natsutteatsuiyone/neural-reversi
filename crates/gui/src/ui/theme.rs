use nsh_core::element::Tokens;
use nsh_core::prelude::{BoxShadow, Hsla, Points, Rgba, pixel_ratio, px};

pub(super) const BACKGROUND: u32 = 0x191b20;
pub(super) const PANEL: u32 = 0x22252b;
pub(super) const SURFACE: u32 = 0x2b2f36;
pub(super) const POPOVER: u32 = 0x30343c;
pub(super) const DIVIDER: u32 = 0x3a3e47;
pub(super) const BORDER: u32 = 0x505762;
pub(super) const BORDER_HOVER: u32 = 0x6c7480;
pub(super) const TEXT: u32 = 0xf1f3f6;
pub(super) const SECONDARY: u32 = 0xb3bac5;
pub(super) const PRIMARY: u32 = 0x177550;
pub(super) const PRIMARY_HOVER: u32 = 0x1c805a;
pub(super) const ACCENT: u32 = 0x64d4a1;
pub(super) const GOLD: u32 = 0xb8956c;
pub(super) const BLUE: u32 = 0x90bcf0;
pub(super) const RED: u32 = 0xff9093;
pub(super) const AI_COLOR: u32 = 0x5fb3c4;

pub(super) const SANS_FONT: &str = if cfg!(target_os = "windows") {
    "Segoe UI"
} else {
    "sans-serif"
};

pub(super) const MONO_FONT: &str = if cfg!(target_os = "windows") {
    "Consolas"
} else {
    "monospace"
};

pub(super) const CHART_FONT: &str = if cfg!(target_os = "windows") {
    "12px Segoe UI"
} else {
    "12px sans-serif"
};

pub(super) const ITEM_RADIUS: Points = px(6.);
pub(super) const CONTROL_RADIUS: Points = px(8.);
pub(super) const CARD_RADIUS: Points = px(12.);
pub(super) const DIALOG_RADIUS: Points = px(16.);

pub(super) fn tokens() -> Tokens {
    let mut tokens = nsh_base::Theme::default().into_tokens();
    for (name, rgb) in [
        ("background", BACKGROUND),
        ("foreground", TEXT),
        ("card", PANEL),
        ("card-foreground", TEXT),
        ("popover", POPOVER),
        ("popover-foreground", TEXT),
        ("primary", PRIMARY),
        ("primary-foreground", 0xffffff),
        ("muted", SURFACE),
        ("muted-foreground", SECONDARY),
        ("border", DIVIDER),
        ("ring", ACCENT),
    ] {
        tokens.set_color(name, color(rgb).into());
    }
    tokens.set_number("radius", CONTROL_RADIUS.0);
    tokens
}

pub(super) fn selected_bg() -> Hsla {
    color(ACCENT).opacity(0.14)
}

pub(super) fn hover_bg() -> Hsla {
    rgba(0xffffff14)
}

pub(super) fn popover_shadow() -> [BoxShadow; 2] {
    shadow(6., 18., -4.)
}

pub(super) fn dialog_shadow() -> [BoxShadow; 2] {
    shadow(16., 40., -8.)
}

fn shadow(y: f32, blur: f32, spread: f32) -> [BoxShadow; 2] {
    [
        BoxShadow {
            offset_y: px(y),
            blur: px(blur),
            spread: px(spread),
            color: rgba(0x00000066).into(),
            ..BoxShadow::default()
        },
        BoxShadow {
            spread: px(1.),
            color: rgba(0xffffff1a).into(),
            ..BoxShadow::default()
        },
    ]
}

pub(super) fn layout_px(value: f32) -> Points {
    let ratio = pixel_ratio();
    let physical = value * ratio;
    // Half-pixel ties round toward zero.
    px((physical.abs() - 0.5).ceil().copysign(physical) / ratio)
}

pub(super) fn stroke_px(value: f32) -> Points {
    if value == 0. {
        px(0.)
    } else {
        px(layout_px(value.max(0.)).0.max(1. / pixel_ratio()))
    }
}

pub(super) fn color(rgb: u32) -> Hsla {
    Rgba {
        r: ((rgb >> 16) & 255) as f32 / 255.,
        g: ((rgb >> 8) & 255) as f32 / 255.,
        b: (rgb & 255) as f32 / 255.,
        a: 1.,
    }
    .into()
}

pub(super) fn rgba(rgba: u32) -> Hsla {
    Rgba {
        r: ((rgba >> 24) & 255) as f32 / 255.,
        g: ((rgba >> 16) & 255) as f32 / 255.,
        b: ((rgba >> 8) & 255) as f32 / 255.,
        a: (rgba & 255) as f32 / 255.,
    }
    .into()
}
