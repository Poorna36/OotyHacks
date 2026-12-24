// Test environment for the route tests: the same mock handlers the dev app uses, plus the browser
// APIs jsdom does not implement.
import { cleanup } from '@testing-library/react';
import { afterEach, vi } from 'vitest';
import { handlers } from '../mocks/handlers';
// Initialise i18next for real. Without it the Shell throws "i18n.changeLanguage is not a function"
// on mount, every page renders the error boundary, and route tests pass while proving nothing.
import '../i18n';

afterEach(cleanup);

// jsdom supplies AbortController/AbortSignal but no fetch, so Request comes from Node (undici).
// undici brand-checks the signal and rejects jsdom's with "Expected signal to be an instance of
// AbortSignal" -- which React Router triggers on every navigation. Drop the signal only when that
// mismatch occurs; nothing here tests request cancellation.
const NativeRequest = globalThis.Request;
globalThis.Request = new Proxy(NativeRequest, {
  construct(target, [input, init]: [RequestInfo | URL, RequestInit?]) {
    try {
      return new target(input, init);
    } catch (error) {
      if (!init?.signal || !String(error).includes('AbortSignal')) throw error;
      return new target(input, { ...init, signal: undefined });
    }
  },
});

// msw/node is not used here: its interceptors patch the same fetch globals this environment is
// already fighting over. Running the handlers straight from a fetch stub keeps
// src/mocks/handlers.ts as the single source of mock data with none of that interference.
// The handlers use relative paths ('/api/inbox'), which msw resolves against the document origin.
// Requests must be built against that same origin or nothing matches.
vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
  const href = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
  const url = new URL(href, window.location.origin);
  const request = new Request(url, typeof input === 'object' && !(input instanceof URL) ? input : init);
  for (const handler of handlers) {
    const result = await handler.run({ request: request.clone(), requestId: crypto.randomUUID() });
    if (result?.response) return result.response;
  }
  throw new Error(`no mock handler for ${request.method} ${url.pathname}${url.search}`);
});

// ---------------------------------------------------------------- jsdom gaps
class Observer {
  observe() {}
  unobserve() {}
  disconnect() {}
  takeRecords() {
    return [];
  }
}
vi.stubGlobal('ResizeObserver', Observer);
vi.stubGlobal('IntersectionObserver', Observer);

Object.defineProperty(window, 'matchMedia', {
  writable: true,
  value: (query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addEventListener: () => {},
    removeEventListener: () => {},
    addListener: () => {},
    removeListener: () => {},
    dispatchEvent: () => false,
  }),
});

window.scrollTo = () => {};
Element.prototype.scrollIntoView = () => {};
if (!URL.createObjectURL) URL.createObjectURL = () => 'blob:test';
if (!URL.revokeObjectURL) URL.revokeObjectURL = () => {};

// jsdom has no canvas or WebGL. Charts, the spectrogram and the 3-D stage all reach for one; give
// them an inert context so a page renders instead of throwing.
HTMLCanvasElement.prototype.getContext = (() => null) as unknown as HTMLCanvasElement['getContext'];

// ECharts and three.js draw nothing useful without a real canvas, and both are slow to construct.
// The route tests check that a page mounts and shows its content, not that pixels are correct.
vi.mock('@/components/ui/echarts', () => ({
  init: () => ({
    setOption: () => {},
    resize: () => {},
    dispose: () => {},
    on: () => {},
    off: () => {},
    getZr: () => ({ on: () => {}, off: () => {} }),
dispatchAction: () => {},
  }),
}));
// The 3-D stage needs WebGL, which jsdom has none of. Stub at the two React components that enter
// three.js rather than at `three` itself, so the mock stays small and predictable.
vi.mock('@/components/stage/Backdrop', async () => {
  const { createElement } = await import('react');
  return { Backdrop: () => createElement('div', { 'data-testid': 'backdrop' }) };
});
vi.mock('@/components/stage/AnimalStage', async () => {
  const { createElement } = await import('react');
  const { subjectFor } = await import('@/three/bodyplan');
  return {
    subjectFor,
    StageCaption: () => createElement('figcaption', { 'data-testid': 'stage-caption' }),
    AnimalStage: ({ children }: { children?: unknown }) =>
      createElement('div', { 'data-testid': 'animal-stage' }, children as never),
  };
});
vi.mock('wavesurfer.js', () => ({
  default: {
    create: () => ({
      on: () => {},
      un: () => {},
      destroy: () => {},
      load: () => Promise.resolve(),
      play: () => {},
      pause: () => {},
      isPlaying: () => false,
      getDuration: () => 0,
      getCurrentTime: () => 0,
      setTime: () => {},
      registerPlugin: (p: unknown) => p,
    }),
  },
}));
