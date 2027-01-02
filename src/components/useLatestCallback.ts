import { useLayoutEffect, useRef, useState, type RefObject } from "react";

/** Stable function identity that always calls the most recent `callback`. */
export function useLatestCallback<Args extends unknown[], Result>(
  callback: (...args: Args) => Result,
): (...args: Args) => Result {
  const ref = useRef(callback);
  useLayoutEffect(() => {
    ref.current = callback;
  });
  const [latest] = useState(() => callLatest(ref));
  return latest;
}

// Made outside the hook, so the stable function never keeps the first callback
// and the render that made it.
function callLatest<Args extends unknown[], Result>(
  ref: RefObject<(...args: Args) => Result>,
): (...args: Args) => Result {
  return (...args) => ref.current(...args);
}
