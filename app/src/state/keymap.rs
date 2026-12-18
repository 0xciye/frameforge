use std::collections::{HashMap, HashSet};
use std::fmt;

use egui::Key;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeyAction {
    PrevImage,
    NextImage,
    NextTodo,
    MarkReviewed,
    ToolSelect,
    ToolDraw,
    ToggleBoxLabels,
    DeleteSelected,
    Undo,
    Redo,
    ZoomIn,
    ZoomOut,
    ZoomReset,
    PanHold,
    OpenFolder,
    UiScaleUp,
    UiScaleDown,
    UiScaleReset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyGroup {
    Label,
    Global,
}

impl KeyAction {
    pub const ALL: &'static [KeyAction] = &[
        KeyAction::PrevImage,
        KeyAction::NextImage,
        KeyAction::NextTodo,
        KeyAction::MarkReviewed,
        KeyAction::ToolSelect,
        KeyAction::ToolDraw,
        KeyAction::ToggleBoxLabels,
        KeyAction::DeleteSelected,
        KeyAction::Undo,
        KeyAction::Redo,
        KeyAction::ZoomIn,
        KeyAction::ZoomOut,
        KeyAction::ZoomReset,
        KeyAction::PanHold,
        KeyAction::OpenFolder,
        KeyAction::UiScaleUp,
        KeyAction::UiScaleDown,
        KeyAction::UiScaleReset,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::PrevImage => "Ảnh trước",
            Self::NextImage => "Ảnh kế tiếp",
            Self::NextTodo => "Ảnh chưa xong kế tiếp",
            Self::MarkReviewed => "Duyệt ảnh và sang kế tiếp",
            Self::ToolSelect => "Chọn / sửa box",
            Self::ToolDraw => "Vẽ lớp gần nhất",
            Self::ToggleBoxLabels => "Ẩn / hiện nhãn box",
            Self::DeleteSelected => "Xóa box / Xóa ảnh",
            Self::Undo => "Hoàn tác",
            Self::Redo => "Làm lại",
            Self::ZoomIn => "Phóng to",
            Self::ZoomOut => "Thu nhỏ",
            Self::ZoomReset => "Vừa khung",
            Self::PanHold => "Giữ để kéo ảnh",
            Self::OpenFolder => "Mở thư mục",
            Self::UiScaleUp => "Phóng to giao diện",
            Self::UiScaleDown => "Thu nhỏ giao diện",
            Self::UiScaleReset => "Đặt lại cỡ giao diện",
        }
    }

    pub fn group(self) -> KeyGroup {
        match self {
            Self::OpenFolder | Self::UiScaleUp | Self::UiScaleDown | Self::UiScaleReset => {
                KeyGroup::Global
            }
            _ => KeyGroup::Label,
        }
    }

    pub fn default_binding(self) -> KeyBinding {
        match self {
            Self::PrevImage => KeyBinding::key(Key::A),
            Self::NextImage => KeyBinding::key(Key::D),
            Self::NextTodo => KeyBinding::key(Key::N),
            Self::MarkReviewed => KeyBinding::key(Key::Enter),
            Self::ToolSelect => KeyBinding::key(Key::V),
            Self::ToolDraw => KeyBinding::key(Key::W),
            Self::ToggleBoxLabels => KeyBinding::key(Key::H),
            Self::DeleteSelected => KeyBinding::key(Key::Delete),
            Self::Undo => KeyBinding::ctrl(Key::Z),
            Self::Redo => KeyBinding::ctrl(Key::Y),
            Self::ZoomIn => KeyBinding::key(Key::Plus),
            Self::ZoomOut => KeyBinding::key(Key::Minus),
            Self::ZoomReset => KeyBinding::key(Key::Num0),
            Self::PanHold => KeyBinding::key(Key::Space),
            Self::OpenFolder => KeyBinding::ctrl(Key::O),
            Self::UiScaleUp => KeyBinding::ctrl(Key::Plus),
            Self::UiScaleDown => KeyBinding::ctrl(Key::Minus),
            Self::UiScaleReset => KeyBinding::ctrl(Key::Num0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KeyBinding {
    pub key: Key,
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
}

impl KeyBinding {
    pub const fn new(key: Key, ctrl: bool, shift: bool, alt: bool) -> Self {
        Self {
            key: normalize_key(key),
            ctrl,
            shift,
            alt,
        }
    }

    pub const fn key(key: Key) -> Self {
        Self::new(key, false, false, false)
    }

    pub const fn ctrl(key: Key) -> Self {
        Self::new(key, true, false, false)
    }

    pub fn display(self) -> String {
        let mut parts: Vec<&str> = Vec::with_capacity(4);
        if self.ctrl {
            parts.push("Ctrl");
        }
        if self.alt {
            parts.push("Alt");
        }
        if self.shift {
            parts.push("Shift");
        }
        parts.push(key_display_name(self.key));
        parts.join(" + ")
    }

    pub fn short_display(self) -> String {
        let mut parts: Vec<&str> = Vec::with_capacity(4);
        if self.ctrl {
            parts.push("Ctrl");
        }
        if self.alt {
            parts.push("Alt");
        }
        if self.shift {
            parts.push("Shift");
        }
        parts.push(key_display_name(self.key));
        parts.join("+")
    }

    fn modifiers_match(self, modifiers: egui::Modifiers) -> bool {
        if modifiers.command != self.ctrl || modifiers.alt != self.alt {
            return false;
        }
        if modifiers.shift == self.shift {
            return true;
        }
        // Typing '+' on a US keyboard typically holds Shift with '='.
        self.key == Key::Plus && !self.shift && modifiers.shift
    }

    fn key_matches(self, pressed: Key) -> bool {
        if self.key == Key::Plus {
            pressed == Key::Plus || pressed == Key::Equals
        } else {
            pressed == self.key
        }
    }

    pub fn pressed(self, input: &egui::InputState) -> bool {
        if !self.modifiers_match(input.modifiers) {
            return false;
        }
        if self.key == Key::Plus {
            input.key_pressed(Key::Plus) || input.key_pressed(Key::Equals)
        } else {
            input.key_pressed(self.key)
        }
    }

    pub fn pressed_no_repeat(self, input: &egui::InputState) -> bool {
        input.events.iter().any(|ev| {
            matches!(
                ev,
                egui::Event::Key {
                    key,
                    pressed: true,
                    repeat: false,
                    modifiers,
                    ..
                } if self.key_matches(*key) && self.modifiers_match(*modifiers)
            )
        })
    }

    pub fn is_down(self, input: &egui::InputState) -> bool {
        if !self.modifiers_match(input.modifiers) {
            return false;
        }
        if self.key == Key::Plus {
            input.key_down(Key::Plus) || input.key_down(Key::Equals)
        } else {
            input.key_down(self.key)
        }
    }

    /// Lowercase character if this is an unmodified single-character key (letter or 1-9)
    /// that would otherwise conflict with class shortcuts.
    pub fn plain_class_char(self) -> Option<char> {
        if self.ctrl || self.alt || self.shift {
            return None;
        }
        key_to_char(self.key)
    }

    pub fn parse(raw: &str) -> Option<Self> {
        let mut ctrl = false;
        let mut shift = false;
        let mut alt = false;
        let mut key = None;
        for token in raw.split('+').map(str::trim).filter(|s| !s.is_empty()) {
            match token.to_ascii_lowercase().as_str() {
                "ctrl" | "control" | "cmd" => ctrl = true,
                "shift" => shift = true,
                "alt" => alt = true,
                _ => {
                    if key.is_some() {
                        return None;
                    }
                    key = key_from_id(token);
                }
            }
        }
        Some(Self::new(key?, ctrl, shift, alt))
    }

    pub fn serialize_token(self) -> String {
        let mut parts: Vec<&str> = Vec::with_capacity(4);
        if self.ctrl {
            parts.push("Ctrl");
        }
        if self.alt {
            parts.push("Alt");
        }
        if self.shift {
            parts.push("Shift");
        }
        parts.push(key_to_id(self.key));
        parts.join("+")
    }
}

impl fmt::Display for KeyBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.display())
    }
}

impl Serialize for KeyBinding {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.serialize_token())
    }
}

impl<'de> Deserialize<'de> for KeyBinding {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        KeyBinding::parse(&raw)
            .ok_or_else(|| serde::de::Error::custom(format!("invalid key binding: {raw}")))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Keymap {
    overrides: HashMap<KeyAction, KeyBinding>,
}

impl Keymap {
    pub fn get(&self, action: KeyAction) -> KeyBinding {
        self.overrides
            .get(&action)
            .copied()
            .unwrap_or_else(|| action.default_binding())
    }

    pub fn is_default(&self, action: KeyAction) -> bool {
        self.get(action) == action.default_binding()
    }

    pub fn is_all_default(&self) -> bool {
        self.overrides.is_empty()
    }

    pub fn is_bound(&self, binding: KeyBinding) -> bool {
        KeyAction::ALL
            .iter()
            .any(|&action| self.get(action) == binding)
    }

    /// Assigns `binding` to `action`. If another action already uses `binding`,
    /// swaps that other action to `action`'s previous binding and returns it.
    pub fn set(&mut self, action: KeyAction, binding: KeyBinding) -> Option<KeyAction> {
        let binding = KeyBinding::new(binding.key, binding.ctrl, binding.shift, binding.alt);
        let prev = self.get(action);
        if prev == binding {
            return None;
        }
        let conflict = KeyAction::ALL
            .iter()
            .copied()
            .find(|&other| other != action && self.get(other) == binding);

        self.set_raw(action, binding);
        if let Some(other) = conflict {
            self.set_raw(other, prev);
        }
        conflict
    }

    fn set_raw(&mut self, action: KeyAction, binding: KeyBinding) {
        if binding == action.default_binding() {
            self.overrides.remove(&action);
        } else {
            self.overrides.insert(action, binding);
        }
    }

    pub fn reset(&mut self, action: KeyAction) -> Option<KeyAction> {
        self.set(action, action.default_binding())
    }

    pub fn reset_all(&mut self) {
        self.overrides.clear();
    }

    pub fn reserved_class_chars(&self) -> HashSet<char> {
        KeyAction::ALL
            .iter()
            .filter_map(|&a| self.get(a).plain_class_char())
            .collect()
    }

    pub fn tooltip(&self, action: KeyAction, label: &str) -> String {
        format!("{label} ({})", self.get(action).short_display())
    }
}

impl Serialize for Keymap {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.overrides.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Keymap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Resiliently ignore unknown action keys or malformed bindings so old/edited files still load.
        let raw = HashMap::<String, String>::deserialize(deserializer).unwrap_or_default();
        let mut overrides = HashMap::new();
        for (k, v) in raw {
            let Ok(action) = serde_json::from_value::<KeyAction>(serde_json::Value::String(k))
            else {
                continue;
            };
            if let Some(binding) = KeyBinding::parse(&v)
                && binding != action.default_binding()
            {
                overrides.insert(action, binding);
            }
        }
        Ok(Self { overrides })
    }
}

/// Captures a bindable key press from the current egui input frame.
/// Returns `Some(None)` if Escape was pressed (cancel), `Some(Some(binding))` if a valid key was pressed,
/// or `None` if no bindable key was pressed yet.
pub fn capture_key_event(input: &egui::InputState) -> Option<Option<KeyBinding>> {
    for ev in &input.events {
        if let egui::Event::Key {
            key,
            pressed: true,
            repeat: false,
            modifiers,
            ..
        } = ev
        {
            if *key == Key::Escape {
                return Some(None);
            }
            if is_bindable_key(*key) {
                let norm = normalize_key(*key);
                // When pressing '+' via Shift+'=', don't store redundant Shift modifier.
                let shift = if norm == Key::Plus && *key == Key::Plus {
                    false
                } else {
                    modifiers.shift
                };
                return Some(Some(KeyBinding::new(
                    norm,
                    modifiers.command,
                    shift,
                    modifiers.alt,
                )));
            }
        }
    }
    None
}

const fn normalize_key(key: Key) -> Key {
    match key {
        Key::Equals => Key::Plus,
        other => other,
    }
}

pub fn is_bindable_key(key: Key) -> bool {
    key != Key::Escape && !key_to_id(normalize_key(key)).is_empty()
}

fn key_to_char(key: Key) -> Option<char> {
    Some(match key {
        Key::A => 'a',
        Key::B => 'b',
        Key::C => 'c',
        Key::D => 'd',
        Key::E => 'e',
        Key::F => 'f',
        Key::G => 'g',
        Key::H => 'h',
        Key::I => 'i',
        Key::J => 'j',
        Key::K => 'k',
        Key::L => 'l',
        Key::M => 'm',
        Key::N => 'n',
        Key::O => 'o',
        Key::P => 'p',
        Key::Q => 'q',
        Key::R => 'r',
        Key::S => 's',
        Key::T => 't',
        Key::U => 'u',
        Key::V => 'v',
        Key::W => 'w',
        Key::X => 'x',
        Key::Y => 'y',
        Key::Z => 'z',
        Key::Num1 => '1',
        Key::Num2 => '2',
        Key::Num3 => '3',
        Key::Num4 => '4',
        Key::Num5 => '5',
        Key::Num6 => '6',
        Key::Num7 => '7',
        Key::Num8 => '8',
        Key::Num9 => '9',
        _ => return None,
    })
}

fn key_display_name(key: Key) -> &'static str {
    match key {
        Key::Num0 => "0",
        Key::Num1 => "1",
        Key::Num2 => "2",
        Key::Num3 => "3",
        Key::Num4 => "4",
        Key::Num5 => "5",
        Key::Num6 => "6",
        Key::Num7 => "7",
        Key::Num8 => "8",
        Key::Num9 => "9",
        Key::Plus | Key::Equals => "+",
        Key::Minus => "-",
        Key::Comma => ",",
        Key::Period => ".",
        Key::Slash => "/",
        Key::Backslash => "\\",
        Key::Semicolon => ";",
        Key::Quote => "'",
        Key::OpenBracket => "[",
        Key::CloseBracket => "]",
        Key::Backtick => "`",
        Key::ArrowUp => "↑",
        Key::ArrowDown => "↓",
        Key::ArrowLeft => "←",
        Key::ArrowRight => "→",
        other => key_to_id(other),
    }
}

fn key_to_id(key: Key) -> &'static str {
    match key {
        Key::A => "A",
        Key::B => "B",
        Key::C => "C",
        Key::D => "D",
        Key::E => "E",
        Key::F => "F",
        Key::G => "G",
        Key::H => "H",
        Key::I => "I",
        Key::J => "J",
        Key::K => "K",
        Key::L => "L",
        Key::M => "M",
        Key::N => "N",
        Key::O => "O",
        Key::P => "P",
        Key::Q => "Q",
        Key::R => "R",
        Key::S => "S",
        Key::T => "T",
        Key::U => "U",
        Key::V => "V",
        Key::W => "W",
        Key::X => "X",
        Key::Y => "Y",
        Key::Z => "Z",
        Key::Num0 => "0",
        Key::Num1 => "1",
        Key::Num2 => "2",
        Key::Num3 => "3",
        Key::Num4 => "4",
        Key::Num5 => "5",
        Key::Num6 => "6",
        Key::Num7 => "7",
        Key::Num8 => "8",
        Key::Num9 => "9",
        Key::F1 => "F1",
        Key::F2 => "F2",
        Key::F3 => "F3",
        Key::F4 => "F4",
        Key::F5 => "F5",
        Key::F6 => "F6",
        Key::F7 => "F7",
        Key::F8 => "F8",
        Key::F9 => "F9",
        Key::F10 => "F10",
        Key::F11 => "F11",
        Key::F12 => "F12",
        Key::Enter => "Enter",
        Key::Space => "Space",
        Key::Tab => "Tab",
        Key::Backspace => "Backspace",
        Key::Delete => "Delete",
        Key::Insert => "Insert",
        Key::Home => "Home",
        Key::End => "End",
        Key::PageUp => "PageUp",
        Key::PageDown => "PageDown",
        Key::ArrowUp => "ArrowUp",
        Key::ArrowDown => "ArrowDown",
        Key::ArrowLeft => "ArrowLeft",
        Key::ArrowRight => "ArrowRight",
        Key::Plus | Key::Equals => "Plus",
        Key::Minus => "Minus",
        Key::Comma => "Comma",
        Key::Period => "Period",
        Key::Slash => "Slash",
        Key::Backslash => "Backslash",
        Key::Semicolon => "Semicolon",
        Key::Quote => "Quote",
        Key::OpenBracket => "OpenBracket",
        Key::CloseBracket => "CloseBracket",
        Key::Backtick => "Backtick",
        _ => "",
    }
}

fn key_from_id(token: &str) -> Option<Key> {
    Some(match token.to_ascii_lowercase().as_str() {
        "a" => Key::A,
        "b" => Key::B,
        "c" => Key::C,
        "d" => Key::D,
        "e" => Key::E,
        "f" => Key::F,
        "g" => Key::G,
        "h" => Key::H,
        "i" => Key::I,
        "j" => Key::J,
        "k" => Key::K,
        "l" => Key::L,
        "m" => Key::M,
        "n" => Key::N,
        "o" => Key::O,
        "p" => Key::P,
        "q" => Key::Q,
        "r" => Key::R,
        "s" => Key::S,
        "t" => Key::T,
        "u" => Key::U,
        "v" => Key::V,
        "w" => Key::W,
        "x" => Key::X,
        "y" => Key::Y,
        "z" => Key::Z,
        "0" | "num0" => Key::Num0,
        "1" | "num1" => Key::Num1,
        "2" | "num2" => Key::Num2,
        "3" | "num3" => Key::Num3,
        "4" | "num4" => Key::Num4,
        "5" | "num5" => Key::Num5,
        "6" | "num6" => Key::Num6,
        "7" | "num7" => Key::Num7,
        "8" | "num8" => Key::Num8,
        "9" | "num9" => Key::Num9,
        "f1" => Key::F1,
        "f2" => Key::F2,
        "f3" => Key::F3,
        "f4" => Key::F4,
        "f5" => Key::F5,
        "f6" => Key::F6,
        "f7" => Key::F7,
        "f8" => Key::F8,
        "f9" => Key::F9,
        "f10" => Key::F10,
        "f11" => Key::F11,
        "f12" => Key::F12,
        "enter" | "return" => Key::Enter,
        "space" => Key::Space,
        "tab" => Key::Tab,
        "backspace" => Key::Backspace,
        "delete" | "del" => Key::Delete,
        "insert" | "ins" => Key::Insert,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" | "pgup" => Key::PageUp,
        "pagedown" | "pgdn" => Key::PageDown,
        "arrowup" | "up" => Key::ArrowUp,
        "arrowdown" | "down" => Key::ArrowDown,
        "arrowleft" | "left" => Key::ArrowLeft,
        "arrowright" | "right" => Key::ArrowRight,
        "plus" | "equals" | "=" => Key::Plus,
        "minus" | "-" => Key::Minus,
        "comma" | "," => Key::Comma,
        "period" | "." => Key::Period,
        "slash" | "/" => Key::Slash,
        "backslash" | "\\" => Key::Backslash,
        "semicolon" | ";" => Key::Semicolon,
        "quote" | "'" => Key::Quote,
        "openbracket" | "[" => Key::OpenBracket,
        "closebracket" | "]" => Key::CloseBracket,
        "backtick" | "`" => Key::Backtick,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keymap_defaults_are_unique_and_roundtrip_json() {
        let mut seen = HashSet::new();
        for &action in KeyAction::ALL {
            let b = action.default_binding();
            assert!(seen.insert(b), "duplicate default binding for {action:?}");
            let token = b.serialize_token();
            assert_eq!(KeyBinding::parse(&token), Some(b));
        }

        let mut km = Keymap::default();
        km.set(KeyAction::PrevImage, KeyBinding::key(Key::Q));
        km.set(KeyAction::Undo, KeyBinding::new(Key::U, true, true, false));
        let json = serde_json::to_string(&km).unwrap();
        let loaded: Keymap = serde_json::from_str(&json).unwrap();
        assert_eq!(loaded, km);
        assert_eq!(loaded.get(KeyAction::PrevImage), KeyBinding::key(Key::Q));
        assert_eq!(
            loaded.get(KeyAction::Undo),
            KeyBinding::new(Key::U, true, true, false)
        );
    }

    #[test]
    fn keymap_set_swaps_conflicting_action() {
        let mut km = Keymap::default();
        let swapped = km.set(KeyAction::PrevImage, KeyBinding::key(Key::D));
        assert_eq!(swapped, Some(KeyAction::NextImage));
        assert_eq!(km.get(KeyAction::PrevImage), KeyBinding::key(Key::D));
        assert_eq!(km.get(KeyAction::NextImage), KeyBinding::key(Key::A));

        // Swapping back restores both to default and clears overrides.
        let swapped_back = km.set(KeyAction::PrevImage, KeyBinding::key(Key::A));
        assert_eq!(swapped_back, Some(KeyAction::NextImage));
        assert!(km.is_all_default());
    }

    #[test]
    fn reserved_class_chars_follow_custom_bindings() {
        let mut km = Keymap::default();
        let defaults = km.reserved_class_chars();
        for ch in ['a', 'd', 'n', 'v', 'w', 'h'] {
            assert!(defaults.contains(&ch));
        }
        km.set(KeyAction::ToolDraw, KeyBinding::key(Key::E));
        let updated = km.reserved_class_chars();
        assert!(updated.contains(&'e'));
        assert!(!updated.contains(&'w'));
    }

    #[test]
    fn invalid_json_entries_fall_back_to_defaults() {
        let loaded: Keymap = serde_json::from_str(
            r#"{"unknown_action":"Q","prev_image":"InvalidKey","next_image":"E"}"#,
        )
        .unwrap();
        assert_eq!(loaded.get(KeyAction::PrevImage), KeyBinding::key(Key::A));
        assert_eq!(loaded.get(KeyAction::NextImage), KeyBinding::key(Key::E));
    }
}
