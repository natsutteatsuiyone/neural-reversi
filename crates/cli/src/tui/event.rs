//! Event handling for the TUI.

use std::time::Duration;

use crossterm::event::{
    self, Event as CrosstermEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEventKind,
};
use ratatui::layout::Rect;

/// Application events.
#[derive(Debug, Clone)]
pub enum Event {
    /// Quit the application
    Quit,
    /// Force quit the application (Ctrl+C)
    ForceQuit,
    /// Move cursor up
    CursorUp,
    /// Move cursor down
    CursorDown,
    /// Move cursor left
    CursorLeft,
    /// Move cursor right
    CursorRight,
    /// Select/confirm action (Enter or Space)
    Select,
    /// Mouse click at board position (row, col)
    Click(usize, usize),
    /// Undo last move
    Undo,
    /// Start a new game
    NewGame,
    /// Show hints
    Hint,
    /// Force AI to move
    Go,
    /// Change game mode
    ChangeMode,
    /// Change AI level
    ChangeLevel,
    /// Open board editor
    EditBoard,
    /// Tab key (for switching tabs/fields)
    Tab,
    /// Shift+Tab (for switching tabs/fields backward)
    BackTab,
    /// Character input (for dialogs)
    Char(char),
    /// Backspace key
    Backspace,
}

/// Screen layout of the rendered board, derived from its inner [`Rect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoardArea {
    pub start_row: u16,
    pub start_col: u16,
    pub cell_width: u16,
    pub cell_height: u16,
}

impl BoardArea {
    /// Minimum inner dimensions required by `BoardWidget` to render.
    pub const MIN_WIDTH: u16 = 36;
    pub const MIN_HEIGHT: u16 = 18;

    /// Builds a [`BoardArea`] from the inner [`Rect`] passed to `BoardWidget`.
    /// Returns [`None`] when the area is too small to render the board.
    #[must_use]
    pub const fn from_inner_rect(area: Rect) -> Option<Self> {
        if area.width < Self::MIN_WIDTH || area.height < Self::MIN_HEIGHT {
            return None;
        }
        Some(Self {
            start_row: area.y + 2,
            start_col: area.x + 3,
            cell_width: 4,
            cell_height: 2,
        })
    }

    /// Maps a terminal `(row, column)` click to a board `(row, col)` square.
    #[must_use]
    pub const fn hit_test(self, row: u16, column: u16) -> Option<(usize, usize)> {
        if row < self.start_row || column < self.start_col {
            return None;
        }
        let rel_row = row - self.start_row;
        let rel_col = column - self.start_col;
        let board_row = rel_row / self.cell_height;
        let board_col = rel_col / self.cell_width;
        if board_row < 8
            && board_col < 8
            && rel_row.is_multiple_of(self.cell_height)
            && rel_col % self.cell_width < 3
        {
            Some((board_row as usize, board_col as usize))
        } else {
            None
        }
    }
}

/// Polls for an event with a timeout.
///
/// When `text_input` is true, letter and digit keys are passed through as
/// `Char` events instead of being mapped to game commands. This is used by
/// text input dialogs like the board editor.
pub fn poll_event(
    timeout: Duration,
    text_input: bool,
    board_area: Option<BoardArea>,
) -> std::io::Result<Option<Event>> {
    if !event::poll(timeout)? {
        return Ok(None);
    }

    match event::read()? {
        CrosstermEvent::Key(key) if key.kind == KeyEventKind::Press => {
            Ok(map_crossterm_key(key, text_input))
        }
        CrosstermEvent::Mouse(mouse) => Ok(map_mouse_event(mouse, board_area)),
        _ => Ok(None),
    }
}

fn map_crossterm_key(key: KeyEvent, text_input: bool) -> Option<Event> {
    if matches!(key.code, KeyCode::BackTab) {
        return Some(Event::BackTab);
    }
    if key.modifiers.contains(KeyModifiers::CONTROL) && matches!(key.code, KeyCode::Char('c' | 'C'))
    {
        return Some(Event::ForceQuit);
    }
    if key
        .modifiers
        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
    {
        return None;
    }
    if text_input {
        Some(map_key_event_text_input(key.code))
    } else {
        Some(map_key_event(key.code))
    }
}

/// Maps a key code to an application event.
fn map_key_event(code: KeyCode) -> Event {
    let code = match code {
        KeyCode::Char(c) => KeyCode::Char(c.to_ascii_lowercase()),
        code => code,
    };
    match code {
        // Quit
        KeyCode::Char('q') | KeyCode::Esc => Event::Quit,

        // Cursor movement - Arrow keys
        KeyCode::Up => Event::CursorUp,
        KeyCode::Down => Event::CursorDown,
        KeyCode::Left => Event::CursorLeft,
        KeyCode::Right => Event::CursorRight,

        // Cursor movement - WASD
        KeyCode::Char('w') => Event::CursorUp,
        KeyCode::Char('s') => Event::CursorDown,
        KeyCode::Char('a') => Event::CursorLeft,
        KeyCode::Char('d') => Event::CursorRight,

        // Cursor movement - Vim style
        KeyCode::Char('k') => Event::CursorUp,
        KeyCode::Char('j') => Event::CursorDown,
        KeyCode::Char('h') => Event::CursorLeft,
        KeyCode::Char('l') => Event::CursorRight,

        // Selection
        KeyCode::Enter | KeyCode::Char(' ') => Event::Select,

        // Game commands
        KeyCode::Char('u') => Event::Undo,
        KeyCode::Char('n') => Event::NewGame,
        KeyCode::Char('i') => Event::Hint,
        KeyCode::Char('g') => Event::Go,
        KeyCode::Char('m') => Event::ChangeMode,
        KeyCode::Char('v') => Event::ChangeLevel,

        // Tab key
        KeyCode::Tab => Event::Tab,

        // Board editor
        KeyCode::Char('e') => Event::EditBoard,

        // Backspace
        KeyCode::Backspace => Event::Backspace,

        // Other characters
        KeyCode::Char(c) => Event::Char(c),

        // Default
        _ => Event::Char('\0'),
    }
}

/// Maps a key code to an application event in text input mode.
///
/// Only special keys (Esc, Enter, Tab, arrows, Backspace) are mapped to
/// their respective events. All printable characters are passed through as
/// `Char` events, allowing text input dialogs to receive raw characters.
fn map_key_event_text_input(code: KeyCode) -> Event {
    match code {
        KeyCode::Esc => Event::Quit,
        KeyCode::Enter => Event::Select,
        KeyCode::Tab => Event::Tab,
        KeyCode::Up => Event::CursorUp,
        KeyCode::Down => Event::CursorDown,
        KeyCode::Left => Event::CursorLeft,
        KeyCode::Right => Event::CursorRight,
        KeyCode::Backspace => Event::Backspace,
        KeyCode::Char(c) => Event::Char(c),
        _ => Event::Char('\0'),
    }
}

/// Maps a mouse event to an application event using the rendered board area.
fn map_mouse_event(
    mouse: crossterm::event::MouseEvent,
    board_area: Option<BoardArea>,
) -> Option<Event> {
    match mouse.kind {
        MouseEventKind::Down(crossterm::event::MouseButton::Left) => {
            let (row, col) = board_area?.hit_test(mouse.row, mouse.column)?;
            Some(Event::Click(row, col))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modified_letters_do_not_trigger_plain_key_commands() {
        let key = |c, modifiers| KeyEvent::new(KeyCode::Char(c), modifiers);

        for text_input in [false, true] {
            assert!(map_crossterm_key(key('n', KeyModifiers::CONTROL), text_input).is_none());
            assert!(map_crossterm_key(key('u', KeyModifiers::ALT), text_input).is_none());
            assert!(matches!(
                map_crossterm_key(
                    key('C', KeyModifiers::CONTROL | KeyModifiers::SHIFT),
                    text_input
                ),
                Some(Event::ForceQuit)
            ));
        }
        assert!(matches!(
            map_crossterm_key(key('n', KeyModifiers::NONE), false),
            Some(Event::NewGame)
        ));
        assert!(matches!(
            map_crossterm_key(key('X', KeyModifiers::SHIFT), true),
            Some(Event::Char('X'))
        ));
    }

    #[test]
    fn board_area_hit_test_tracks_rendered_rect_and_rejects_borders() {
        assert!(BoardArea::from_inner_rect(Rect::new(0, 0, 35, 18)).is_none());
        assert!(BoardArea::from_inner_rect(Rect::new(0, 0, 36, 17)).is_none());

        let area = BoardArea::from_inner_rect(Rect::new(5, 10, 40, 20)).unwrap();
        // Top-left cell (0, 0) spans x = 5 + 3 ..= 5 + 5, y = 10 + 2.
        assert_eq!(area.hit_test(12, 8), Some((0, 0)));
        assert_eq!(area.hit_test(12, 10), Some((0, 0)));
        // Vertical separator between col 0 and col 1.
        assert_eq!(area.hit_test(12, 11), None);
        // Horizontal separator between row 0 and row 1.
        assert_eq!(area.hit_test(13, 8), None);
        // Bottom-right cell (7, 7) at x = 8 + 7*4 = 36, y = 12 + 7*2 = 26.
        assert_eq!(area.hit_test(26, 36), Some((7, 7)));
        assert_eq!(area.hit_test(26, 38), Some((7, 7)));
        // Outside board bounds.
        assert_eq!(area.hit_test(26, 39), None);
        assert_eq!(area.hit_test(28, 36), None);
        assert_eq!(area.hit_test(11, 8), None);
    }
}
