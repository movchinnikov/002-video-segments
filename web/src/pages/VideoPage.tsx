import { useEffect, useState } from 'react';
import Player from '../Player';
import { gql, isFinal, pct, Video, VIDEO_QUERY } from '../api';

export default function VideoPage({ id }: { id: string }) {
  const [video, setVideo] = useState<Video | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [missing, setMissing] = useState(false);
  const [reload, setReload] = useState(0);

  // poll every 2 s until the job is ready or failed
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      try {
        const d = await gql<{ video: Video | null }>(VIDEO_QUERY, { id });
        if (!alive) return;
        if (!d.video) return setMissing(true);
        setVideo(d.video);
        setError(null);
        if (!isFinal(d.video)) timer = setTimeout(load, 2000);
      } catch (e) {
        if (alive) { setError((e as Error).message); timer = setTimeout(load, 4000); }
      }
    };
    load();
    return () => { alive = false; clearTimeout(timer); };
  }, [id, reload]);

  async function reprocess() {
    await gql('mutation($id: UUID!) { reprocess(id: $id) }', { id });
    setReload((n) => n + 1);
  }

  if (missing) return <p className="error">Video not found. <a href="#/">Back to the library</a></p>;
  if (!video) return error ? <p className="error">Cannot load the video: {error}</p> : <p className="muted">Loading…</p>;

  const failed = video.status === 'failed';
  const mark = (done: boolean) => (done ? '✓' : failed ? '✕' : video.status === 'processing' ? '…' : '○');
  const steps: [boolean, string][] = [
    [true, 'Uploaded to MinIO (bucket sources)'],
    [video.hlsReady, 'HLS ladder packaged (master.m3u8)'],
    [video.dashReady, 'DASH manifest packaged (manifest.mpd)'],
    [video.analyzed, 'X-CLIP embedding and category scores stored'],
  ];

  return (
    <>
      <p><a href="#/">← Library</a></p>
      <div className="row">
        <h1>{video.title}</h1>
        <span className={`chip ${video.status}`}>{video.status}</span>
      </div>
      <div className="muted small">
        {video.durationSec ? `${Math.round(video.durationSec)} s` : ''}{video.width ? ` · source ${video.width}×${video.height}` : ''}
      </div>
      {video.error && <p className="error">{video.error}</p>}

      <div className="two">
        <section className="card">
          <h2>Processing</h2>
          <ul className="steps">
            {steps.map(([done, label]) => (
              <li key={label} className={done ? 'done' : ''}><span className="mark">{mark(done)}</span> {label}</li>
            ))}
          </ul>
          {(failed || video.status === 'ready') && <button onClick={reprocess}>Re-run X-CLIP + CLAP</button>}
        </section>

        <section className="card">
          <h2>Segments</h2>
          {video.analyzed ? (
            <>
              <div className="segments">
                {video.segments.map((s) => <span key={s.category} className="seg big">{s.category} {pct(s.score)}</span>)}
              </div>
              <h3>All X-CLIP scores</h3>
              {video.categories.map((c) => (
                <div key={c.category} className="score">
                  <span className="name">{c.category}</span>
                  <div className="bar"><div style={{ width: pct(c.score) }} /></div>
                  <span className="val">{pct(c.score)}</span>
                </div>
              ))}
              <p className="muted small">Scores are relative to this list of 14 categories and sum to 100%. A segment is a score of 25% or more.</p>
            </>
          ) : (
            <p className="muted">{failed ? 'No scores: the analysis did not finish.' : 'Waiting for X-CLIP…'}</p>
          )}
        </section>
      </div>

      {video.analyzed && video.captions.length > 0 && (
        <section className="card">
          <h2>What X-CLIP sees</h2>
          <p className="big">“{video.captions[0].prompt}”</p>
          <ul className="steps">
            {video.captions.map((c) => (
              <li key={c.prompt}>{c.prompt} <span className="muted small">· {c.category} · {pct(c.score)}</span></li>
            ))}
          </ul>
          <p className="muted small">X-CLIP does not write text: these are the prompts from our list that match the frames best.</p>
        </section>
      )}

      {video.analyzed && (
        <section className="card">
          <h2>What CLAP hears</h2>
          {video.audioTags.length > 0 ? (
            <>
              {video.audioTags.map((a) => (
                <div key={a.label} className="score">
                  <span className="name">{a.label}</span>
                  <div className="bar"><div style={{ width: pct(a.score) }} /></div>
                  <span className="val">{pct(a.score)}</span>
                </div>
              ))}
              <p className="muted small">CLAP matches the soundtrack (up to 3 windows of 10 s) against a list of sound descriptions. Top 5 shown.</p>
            </>
          ) : (
            <p className="muted">No audible soundtrack in this video.</p>
          )}
        </section>
      )}

      <section className="card">
        <h2>Player</h2>
        {video.hlsReady || video.dashReady
          ? <Player hlsUrl={video.hlsUrl} dashUrl={video.dashUrl} />
          : <p className="muted">The streams are not ready yet.</p>}
      </section>

      <div className="two">
        <section className="card">
          <h2>Bitrate ladder</h2>
          {video.renditions.length === 0 ? <p className="muted">Not produced yet.</p> : (
            <table>
              <thead><tr><th>Rendition</th><th>Resolution</th><th>Bandwidth</th></tr></thead>
              <tbody>
                {video.renditions.map((r) => (
                  <tr key={r.name}><td>{r.name}</td><td>{r.width}×{r.height}</td><td>{Math.round(r.bandwidth / 1000)} kbps</td></tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
        <section className="card">
          <h2>Similar videos</h2>
          {video.related.length === 0 ? <p className="muted">Needs at least two analyzed videos.</p> : (
            <ul className="plain">
              {video.related.map((r) => (
                <li key={r.id}><a href={`#/video/${r.id}`}>{r.title}</a> <span className="muted small">cosine {r.similarity.toFixed(3)}</span></li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </>
  );
}

