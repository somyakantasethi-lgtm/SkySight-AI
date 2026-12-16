import { Download, Film, PlayCircle } from "lucide-react";
import type { RecordingInfo } from "../types";
import { formatBytes } from "../format";

export function VideoPlayer({ recording, title }: { recording: RecordingInfo; title?: string }) {
  if (!recording.available || !recording.url) {
    return (
      <div className="video-missing">
        <Film size={30} />
        <div>
          <strong>No annotated video for this session</strong>
          <p>
            Recordings are produced by live web sessions. Older CLI sessions only store detections and trajectories.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="video-player">
      <video controls preload="metadata" playsInline src={recording.url}>
        <track kind="captions" />
      </video>
      <div className="video-bar">
        <span>
          <PlayCircle size={15} /> {title ?? "Annotated session"} · {formatBytes(recording.bytes)}
        </span>
        <a className="btn btn-ghost btn-sm" href={recording.download_url ?? recording.url} download>
          <Download size={15} /> Download MP4
        </a>
      </div>
    </div>
  );
}
