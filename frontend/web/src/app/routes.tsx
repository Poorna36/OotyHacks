import { type ComponentType } from 'react';
import { redirect, type RouteObject } from 'react-router';
import Shell from './Shell';

/** Each page's code, loaded on first visit and warmed in the background once the first page is up. */
export const PAGES = {
  home: () => import('../features/home/Home'),
  observations: () => import('../features/observations/Observations'),
  sites: () => import('../features/sites/Sites'),
  feed: () => import('../features/feed/Feed'),
  observation: () => import('../features/observation/Observation'),
  discover: () => import('../features/discover/Discover'),
  inbox: () => import('../features/inbox/Inbox'),
  soundscape: () => import('../features/soundscape/Soundscape'),
  analyze: () => import('../features/analyze/Analyze'),
  ecology: () => import('../features/ecology/Ecology'),
  ghost: () => import('../features/ghost/Ghost'),
  data: () => import('../features/data-health/DataHealth'),
  trust: () => import('../features/trust/Trust'),
};

const lazy = (load: () => Promise<{ default: ComponentType }>) => () => load().then((m) => ({ Component: m.default }));

/**
 * The app's routes. main.tsx builds a browser router from these; the route tests build a memory
 * router from the same array, so a route cannot be added without being covered.
 */
export const routes: RouteObject[] = [
  {
    element: <Shell />,
    hydrateFallbackElement: <div className="p-10 font-mono text-ink-2">Shola…</div>,
    children: [
      { path: '/', lazy: lazy(PAGES.home) },
      { path: '/observations', lazy: lazy(PAGES.observations) },
      { path: '/sites', lazy: lazy(PAGES.sites) },
      { path: '/overview', loader: () => redirect('/observations') }, // old address
      { path: '/feed', lazy: lazy(PAGES.feed) },
      { path: '/obs/:id', lazy: lazy(PAGES.observation) },
      { path: '/discover/:cid?', lazy: lazy(PAGES.discover) },
      { path: '/inbox', lazy: lazy(PAGES.inbox) },
      { path: '/soundscapes', lazy: lazy(PAGES.soundscape) },
      { path: '/soundscape/:id', lazy: lazy(PAGES.soundscape) },
      { path: '/analyze', lazy: lazy(PAGES.analyze) },
      { path: '/ecology', lazy: lazy(PAGES.ecology) },
      { path: '/ghost', lazy: lazy(PAGES.ghost) },
      { path: '/data', lazy: lazy(PAGES.data) },
      { path: '/trust', lazy: lazy(PAGES.trust) },
    ],
  },
];
