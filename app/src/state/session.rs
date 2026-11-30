use serde::Deserialize;
use serde_json::Value;

use crate::state::project::ProjectState;

pub const MAX_SESSION_SAVE_WAIT_MS: u64 = 15_000;

#[derive(Debug, Clone, Deserialize)]
pub struct SessionSnapshot {
    #[serde(default)]
    pub available: bool,
    #[serde(default)]
    pub project: Option<ProjectState>,
    #[serde(default)]
    pub session: Option<Value>,
    #[serde(default)]
    pub original_project_exists: bool,
    #[serde(default)]
    pub original_project_unchanged: bool,
}

pub fn session_save_debounce_ms(image_count: usize, light: bool) -> u64 {
    if light || image_count < 2_000 {
        900
    } else if image_count < 10_000 {
        2_500
    } else {
        5_000
    }
}

pub fn session_save_delay_ms(image_count: usize, light: bool, elapsed_since_first_ms: u64) -> u64 {
    let debounce = session_save_debounce_ms(image_count, light);
    let remaining_cap = MAX_SESSION_SAVE_WAIT_MS.saturating_sub(elapsed_since_first_ms);
    debounce.min(remaining_cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_debounce_scales_and_caps_at_15s() {
        assert_eq!(session_save_debounce_ms(50_000, true), 900);
        assert_eq!(session_save_debounce_ms(500, false), 900);
        assert_eq!(session_save_debounce_ms(2_000, false), 2_500);
        assert_eq!(session_save_debounce_ms(10_000, false), 5_000);

        assert_eq!(session_save_delay_ms(10_000, false, 12_000), 3_000);
        assert_eq!(session_save_delay_ms(10_000, false, 16_000), 0);
    }
}
