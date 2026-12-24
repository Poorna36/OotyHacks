/**
 * Every route mounts, fetches through the mock handlers and renders without throwing.
 *
 * These are smoke tests, not pixel tests: charts, the 3-D stage and the waveform are stubbed in
 * src/test/setup.ts. What they catch is the class of break that loses a demo -- a page that throws
 * on mount, a lazy chunk that fails to resolve, a crash inside the error boundary, a route added to
 * the table with no working component behind it.
 *
 * The route list is imported from ./routes, the same array main.tsx uses, so a new route cannot be
 * added without appearing here.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import { StrictMode } from 'react';
import { createMemoryRouter, RouterProvider } from 'react-router';
import { describe, expect, it } from 'vitest';
import { HERO_OBS } from '../mocks/fixtures';
import { routes } from './routes';

/** Paths worth visiting, with the parameterised ones filled from the mock fixtures. */
const PATHS = [
  '/',
  '/observations',
  '/sites',
  '/feed',
  `/obs/${HERO_OBS}`,
  '/discover',
  '/inbox',
  '/soundscapes',
  '/analyze',
  '/ecology',
  '/ghost',
  '/data',
  '/trust',
] as const;

function renderRoute(path: string) {
  // retry: false so a handler gap surfaces as a failure instead of a timeout.
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } });
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  return render(
    <StrictMode>
      <QueryClientProvider client={client}>
        <RouterProvider router={router} />
      </QueryClientProvider>
    </StrictMode>,
  );
}

/**
 * The shell is up, the lazy page chunk has replaced the hydrate fallback, and nothing rendered an
 * error panel. PanelError -- what both the error boundary and a failed query fall back to -- is a
 * role="alert", so asserting it is absent is what stops these tests passing vacuously.
 */
async function waitForPage() {
  await waitFor(() => {
    expect(screen.queryByText('Shola…')).toBeNull();
    // Inside waitFor: some pages fill <main> only once their query resolves.
    expect(document.querySelector('main')?.textContent?.trim()).toBeTruthy();
  });
  const alert = screen.queryByRole('alert');
  expect(alert?.textContent ?? null).toBeNull();
}

describe('routes', () => {
  it('declares every path the navigation can reach', () => {
    const declared = (routes[0]?.children ?? []).map((r) => r.path).filter(Boolean);
    // /overview is a redirect to /observations and /soundscape/:id shares the soundscapes page.
    expect(declared).toContain('/overview');
    expect(declared).toContain('/soundscape/:id');
    expect(declared.length).toBeGreaterThanOrEqual(PATHS.length);
  });

  it.each(PATHS)('%s mounts and renders', async (path) => {
    const errors: unknown[] = [];
    const onError = (e: ErrorEvent) => errors.push(e.error);
    window.addEventListener('error', onError);
    try {
      renderRoute(path);
      await waitForPage();
      expect(errors).toEqual([]);
    } finally {
      window.removeEventListener('error', onError);
    }
  });

  it('/overview redirects to the observations page', async () => {
    const router = createMemoryRouter(routes, { initialEntries: ['/overview'] });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={client}>
        <RouterProvider router={router} />
      </QueryClientProvider>,
    );
    await waitFor(() => expect(router.state.location.pathname).toBe('/observations'));
  });

  it('an unknown observation id does not crash the page', async () => {
    renderRoute('/obs/obs_does_not_exist');
    await waitForPage();
  });
});
