import { useId } from "react";
import type { BackgroundBlurMode } from "../types";

export function BackgroundBlurSelect({ value, onChange, disabled }: {
  value: BackgroundBlurMode;
  onChange: (mode: BackgroundBlurMode) => void;
  disabled: boolean;
}) {
  const id = useId();
  return (
    <p className="field">
      <label htmlFor={id}>Background blur for all picks</label>
      <select
        id={id}
        value={value}
        disabled={disabled}
        onChange={(event) => {
          const mode = event.target.value;
          if (mode === "auto" || mode === "on" || mode === "off") onChange(mode);
        }}
      >
        <option value="auto">Auto (rink and boards)</option>
        <option value="on">On (when a player is detected)</option>
        <option value="off">Off</option>
      </select>
    </p>
  );
}
