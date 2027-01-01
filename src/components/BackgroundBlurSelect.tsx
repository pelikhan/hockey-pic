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
        <option value="off">Off</option>
        <option value="auto">Auto (portrait face closeups on rink)</option>
        <option value="on">On (portrait face closeups)</option>
      </select>
    </p>
  );
}
