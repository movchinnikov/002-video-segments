const GATEWAY = import.meta.env.VITE_GATEWAY_URL as string;
export const UPLOAD_URL = import.meta.env.VITE_UPLOAD_URL as string;

export type CategoryScore = { category: string; score: number };
export type Caption = { prompt: string; category: string; score: number };
export type AudioTag = { label: string; score: number };
export type Rendition = { name: string; width: number; height: number; bandwidth: number };
export type Related = { id: string; title: string; similarity: number };

export type Video = {
  id: string;
  title: string;
  status: 'uploaded' | 'processing' | 'ready' | 'failed';
  error: string | null;
  durationSec: number | null;
  width: number | null;
  height: number | null;
  createdAt: string;
  hlsReady: boolean;
  dashReady: boolean;
  analyzed: boolean;
  hlsUrl: string | null;
  dashUrl: string | null;
  renditions: Rendition[];
  categories: CategoryScore[];
  segments: CategoryScore[];
  captions: Caption[];
  audioTags: AudioTag[];
  related: Related[];
};

export async function gql<T>(query: string, variables?: Record<string, unknown>): Promise<T> {
  const res = await fetch(GATEWAY, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, variables }),
  });
  if (!res.ok) throw new Error(`gateway answered ${res.status}`);
  const json = await res.json();
  if (json.errors?.length) throw new Error(json.errors[0].message);
  return json.data as T;
}

export const VIDEOS_QUERY = `query { videos {
  id title status error durationSec width height createdAt hlsReady dashReady analyzed
  segments { category score } } }`;

export const VIDEO_QUERY = `query($id: UUID!) { video(id: $id) {
  id title status error durationSec width height createdAt hlsReady dashReady analyzed hlsUrl dashUrl
  renditions { name width height bandwidth }
  categories { category score }
  segments { category score }
  captions { prompt category score }
  audioTags { label score }
  related { id title similarity } } }`;

/** multipart upload straight to the videos service, with progress */
export function uploadVideo(file: File, title: string, onProgress: (pct: number) => void): Promise<string> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('file', file);
    if (title.trim()) form.append('title', title.trim());
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${UPLOAD_URL}/videos`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 100));
    xhr.onload = () =>
      xhr.status >= 200 && xhr.status < 300 ? resolve(JSON.parse(xhr.responseText).id) : reject(new Error(`upload failed (${xhr.status}) ${xhr.responseText}`));
    xhr.onerror = () => reject(new Error('upload failed: network error'));
    xhr.send(form);
  });
}

export const pct = (score: number) => `${Math.round(score * 100)}%`;
export const isFinal = (v: Pick<Video, 'status'>) => v.status === 'ready' || v.status === 'failed';

