export interface LiveAnnouncerProps {
  /** Status updates, read when the screen reader is idle. */
  politeMessage?: string;
  /** Errors, read immediately. */
  assertiveMessage?: string;
}

/**
 * Keep this mounted permanently: a live region only announces changes made after
 * it exists. Content behind an open modal is inert and is not announced, so
 * dialogs render their own region through `ModalDialog`'s `statusMessage`.
 */
export function LiveAnnouncer({
  politeMessage = "",
  assertiveMessage = "",
}: LiveAnnouncerProps) {
  return (
    <>
      <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {politeMessage}
      </div>
      <div className="sr-only" role="alert" aria-live="assertive" aria-atomic="true">
        {assertiveMessage}
      </div>
    </>
  );
}
