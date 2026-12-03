import { useEffect, useRef, useState } from 'react';
import { gql, isFinal, pct, uploadVideo, Video, VIDEOS_QUERY } from '../api';

export default function Library() {
  const [videos, setVideos] = useState<Video[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [title, setTitle] = useState('');
  const [progress, setProgress] = useState<number | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let alive = true;
    const load = () =>
      gql<{ videos: Video[] }>(VIDEOS_QUERY)
        .then((d) => alive && (setVideos(d.videos), setError(null)))
        .catch((e: Error) => alive && setError(e.message));
    load();
    const t = setInterval(load, 3000);
    return () => { alive = false; clearInterval(t); };
  }, []);

  async function onUpload(e: React.FormEvent) {
    e.preventDefault();
    const file = fileRef.current?.files?.[0];
    if (!file) return setUploadError('Choose a video file first.');
    setUploadError(null);
    setProgress(0);
    try {
      const id = await uploadVideo(file, title, setProgress);
      window.location.hash = `#/video/${id}`;
    } catch (err) {
      setUploadError((err as Error).message);
      setProgress(null);
    }
  }

  return (
    <>
      <section className="card">
        <h2>Add a video</h2>
        <form onSubmit={onUpload} className="upload">
          <input type="file" accept="video/*" ref={fileRef} />
          <input type="text" placeholder="Title (optional)" value={title} onChange={(e) => setTitle(e.target.value)} />
          <button type="submit" disabled={progress !== null}>{progress === null ? 'Upload' : `Uploading ${progress}%`}</button>
        </form>
        {progress !== null && <div className="bar"><div style={{ width: `${progress}%` }} /></div>}
        {uploadError && <p className="error">{uploadError}</p>}
        <p className="muted small">The file goes to MinIO, then ffmpeg builds HLS and DASH, and X-CLIP assigns the categories.</p>
      </section>

      <h2>Library</h2>
      {error && <p className="error">Cannot load videos: {error}</p>}
      {!videos && !error && <p className="muted">Loading…</p>}
      {videos && videos.length === 0 && <p className="muted">No videos yet. Upload the first one above.</p>}
      <div className="grid">
        {videos?.map((v) => (
          <a key={v.id} href={`#/video/${v.id}`} className="card video">
            <div className="row">
              <strong>{v.title}</strong>
              <span className={`chip ${v.status}`}>{v.status}</span>
            </div>
            <div className="muted small">
              {v.durationSec ? `${Math.round(v.durationSec)} s` : '…'}{v.width ? ` · ${v.width}×${v.height}` : ''}
            </div>
            <div className="segments">
              {isFinal(v) && v.segments.length > 0
                ? v.segments.map((s) => <span key={s.category} className="seg">{s.category} {pct(s.score)}</span>)
                : <span className="muted small">{v.status === 'failed' ? 'processing failed' : 'segments appear when processing ends'}</span>}
            </div>
          </a>
        ))}
      </div>
    </>
  );
}

