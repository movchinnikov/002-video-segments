import { useEffect, useState } from 'react';
import Library from './pages/Library';
import VideoPage from './pages/VideoPage';

function useHash(): string {
  const [hash, setHash] = useState(window.location.hash);
  useEffect(() => {
    const on = () => setHash(window.location.hash);
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  return hash;
}

export default function App() {
  const hash = useHash();
  const match = hash.match(/^#\/video\/([0-9a-fA-F-]{36})$/);
  return (
    <>
      <header className="top">
        <a href="#/" className="brand">Video segments</a>
        <span className="muted">upload · HLS + DASH · X-CLIP categories</span>
      </header>
      <main>{match ? <VideoPage id={match[1]} /> : <Library />}</main>
    </>
  );
}

