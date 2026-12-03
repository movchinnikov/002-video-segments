import { useEffect, useRef, useState } from 'react';
import Hls from 'hls.js';
import * as dashjs from 'dashjs';

type Props = { hlsUrl: string | null; dashUrl: string | null };
type Level = { index: number; label: string };

/** One <video>, two protocols. The player picks the rendition itself (ABR); the menu forces one to prove the ladder. */
export default function Player({ hlsUrl, dashUrl }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const hlsRef = useRef<Hls | null>(null);
  const dashRef = useRef<any>(null);
  const [mode, setMode] = useState<'hls' | 'dash'>(hlsUrl ? 'hls' : 'dash');
  const [levels, setLevels] = useState<Level[]>([]);
  const [quality, setQuality] = useState(-1);
  const [playing, setPlaying] = useState('');
  const url = mode === 'hls' ? hlsUrl : dashUrl;

  useEffect(() => {
    const video = videoRef.current!;
    setLevels([]); setQuality(-1); setPlaying('');
    let hls: Hls | null = null;
    let dash: any = null;
    if (!url) return;

    if (mode === 'hls') {
      if (Hls.isSupported()) {
        hls = new Hls();
        hls.loadSource(url);
        hls.attachMedia(video);
        hls.on(Hls.Events.MANIFEST_PARSED, (_e, data) =>
          setLevels(data.levels.map((l, i) => ({ index: i, label: `${l.height}p · ${Math.round(l.bitrate / 1000)} kbps` }))));
        hls.on(Hls.Events.LEVEL_SWITCHED, (_e, data) => setPlaying(`${hls!.levels[data.level].height}p`));
      } else {
        video.src = url; // Safari plays HLS natively
      }
      hlsRef.current = hls;
    } else {
      dash = dashjs.MediaPlayer().create();
      dash.initialize(video, url, false);
      const list = () => dash.getBitrateInfoListFor('video') as any[];
      dash.on('streamInitialized', () =>
        setLevels(list().map((b, i) => ({ index: i, label: `${b.height}p · ${Math.round(b.bitrate / 1000)} kbps` }))));
      dash.on('qualityChangeRendered', (e: any) => {
        if (e.mediaType === 'video' && list()[e.newQuality]) setPlaying(`${list()[e.newQuality].height}p`);
      });
      dashRef.current = dash;
    }
    return () => {
      hls?.destroy();
      dash?.reset();
      video.removeAttribute('src');
      video.load();
    };
  }, [mode, url]);

  function pick(i: number) {
    setQuality(i);
    if (mode === 'hls' && hlsRef.current) hlsRef.current.currentLevel = i;
    if (mode === 'dash' && dashRef.current) {
      const d = dashRef.current;
      d.updateSettings({ streaming: { abr: { autoSwitchBitrate: { video: i === -1 } } } });
      if (i >= 0) d.setQualityFor('video', i);
    }
  }

  return (
    <div>
      <video ref={videoRef} controls playsInline className="player" />
      <div className="row player-bar">
        <div className="switch">
          <button className={mode === 'hls' ? 'on' : ''} disabled={!hlsUrl} onClick={() => setMode('hls')}>HLS</button>
          <button className={mode === 'dash' ? 'on' : ''} disabled={!dashUrl} onClick={() => setMode('dash')}>DASH</button>
        </div>
        <label className="small">
          Quality{' '}
          <select value={quality} onChange={(e) => pick(Number(e.target.value))}>
            <option value={-1}>Auto</option>
            {levels.map((l) => <option key={l.index} value={l.index}>{l.label}</option>)}
          </select>
        </label>
        <span className="muted small">{playing ? `playing ${playing}` : ''}</span>
      </div>
      <p className="muted small">Manifest: <a href={url ?? '#'} target="_blank" rel="noreferrer">{url ?? 'not ready'}</a></p>
    </div>
  );
}

