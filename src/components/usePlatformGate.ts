import { useCallback, useEffect, useRef, useState } from "react";
import { runPlatformPreflight, type PlatformGateReport } from "../lib/platformGate";

export interface PlatformGateState {
  /** Null until the first preflight completes. Treat null as "not allowed yet". */
  report: PlatformGateReport | null;
  isChecking: boolean;
  recheck: () => void;
}

export function usePlatformGate(): PlatformGateState {
  const [report, setReport] = useState<PlatformGateReport | null>(null);
  const [isChecking, setIsChecking] = useState(true);
  const latestRun = useRef(0);

  const recheck = useCallback(() => {
    const run = ++latestRun.current;
    setIsChecking(true);
    void runPlatformPreflight().then((next) => {
      if (run !== latestRun.current) return;
      setReport(next);
      setIsChecking(false);
    });
  }, []);

  useEffect(() => {
    recheck();
    return () => {
      latestRun.current += 1;
    };
  }, [recheck]);

  return { report, isChecking, recheck };
}
