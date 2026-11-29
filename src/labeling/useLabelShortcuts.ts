import { useEffect, useRef } from "react";

type LabelShortcutHandlers = {
  active: boolean;
  onKeyDown: (event: globalThis.KeyboardEvent) => void;
  onSpaceHeldChange: (held: boolean) => void;
};

export function useLabelShortcuts({ active, onKeyDown, onSpaceHeldChange }: LabelShortcutHandlers) {
  const keyHandler = useRef(onKeyDown);
  keyHandler.current = onKeyDown;

  useEffect(() => {
    const listener = (event: globalThis.KeyboardEvent) => keyHandler.current(event);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  useEffect(() => {
    if (!active) {
      onSpaceHeldChange(false);
      return;
    }
    const typing = (event: globalThis.KeyboardEvent) => (event.target as HTMLElement | null)?.closest?.("input, textarea, select, [contenteditable='true']");
    const down = (event: globalThis.KeyboardEvent) => {
      if (event.code === "Space" && !typing(event)) {
        event.preventDefault();
        onSpaceHeldChange(true);
      }
    };
    const up = (event: globalThis.KeyboardEvent) => { if (event.code === "Space") onSpaceHeldChange(false); };
    const blur = () => onSpaceHeldChange(false);
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
    };
  }, [active, onSpaceHeldChange]);
}
