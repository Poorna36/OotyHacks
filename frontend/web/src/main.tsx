import '@fontsource-variable/schibsted-grotesk/wght.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/600.css';
import '@fontsource/noto-sans-tamil/400.css';
import '@fontsource/noto-sans-tamil/600.css';
import './styles/app.css';
import './i18n';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { createBrowserRouter, RouterProvider } from 'react-router';
import { PAGES, routes } from './app/routes';

const router = createBrowserRouter(routes);
/** Download every page's code when the browser is idle, so a click never waits for it. */
function warmPages() {
  const all = () => Object.values(PAGES).forEach((load) => void load().catch(() => undefined));
  if ('requestIdleCallback' in window) window.requestIdleCallback(all, { timeout: 4000 });
  else setTimeout(all, 1500);
}
const client = new QueryClient({ defaultOptions: { queries: { staleTime: 60_000, retry: 1 } } });

async function start() {
  if (import.meta.env.VITE_MOCKS === '1') {
    await (await import('./mocks/browser')).startMocks();
    // A hard reload (Ctrl+Shift+R) skips the mock service worker, so every request would go to the
    // missing backend. Reload once normally to hand the page back to the worker.
    if (!navigator.serviceWorker?.controller && !sessionStorage.getItem('mock-reload')) {
      sessionStorage.setItem('mock-reload', '1');
      location.reload();
      return;
    }
    sessionStorage.removeItem('mock-reload');
  }
  createRoot(document.getElementById('root')!).render(
    <StrictMode><QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider></StrictMode>,
  );
  warmPages();
}
void start();
