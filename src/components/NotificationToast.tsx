import { X } from "lucide-react";
import { ActionButton } from "./ActionButton";

interface NotificationToastProps {
  label: string;
  report: { title: string; notes: string[] };
  failed: boolean;
  onDismiss: () => void;
}

export function NotificationToast({ label, report, failed, onDismiss }: NotificationToastProps) {
  return (
    <section className={`notification-toast${failed ? " notification-toast--fail" : ""}`} aria-label={label}>
      <div className="save-status__report">
        <p className="save-status__title">{report.title}</p>
        {report.notes.map((note) => <p key={note}>{note}</p>)}
      </div>
      <ActionButton icon={<X size={16} />} onClick={onDismiss}>Close</ActionButton>
    </section>
  );
}
