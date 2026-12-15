// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { StrictMode } from 'react';
import { afterEach, expect, it } from 'vitest';
import { AssistantMessage } from './Message';
import type { Block } from './types';

afterEach(cleanup);

const answer = (text: string) => (
  <StrictMode>
    <AssistantMessage blocks={[{ type: 'answer', text }]} />
  </StrictMode>
);

it('opens web references without a referrer or opener and keeps other labels readable', () => {
  render(answer('[Details](https://docs.example/page?q=1#notes) [Archive](ftp://docs.example) [Local](notes.md)'));
  const link = screen.getByRole('link');
  expect(link.textContent).toBe('Details');
  expect(link.getAttribute('href')).toBe('https://docs.example/page?q=1#notes');
  expect(link.getAttribute('target')).toBe('_blank');
  expect(link.getAttribute('rel')?.split(' ')).toEqual(expect.arrayContaining(['noopener', 'noreferrer']));
  expect(document.body.textContent).toContain('Archive');
  expect(document.body.textContent).toContain('Local');
});

it('applies the same navigation policy to tool results and preserves snippets', () => {
  const block: Block = {
    type: 'tool', names: ['search_web'], args: [{ query: 'example' }],
    results: [{ status: 'ok', hits: [
      { title: 'Docs', href: 'https://docs.example/page' },
      { title: 'Notes', href: 'notes.md', snippet: 'Relevant passage' },
      { title: 'Uploaded', snippet: 'Page one' },
    ] }],
  };
  const { container } = render(<AssistantMessage blocks={[block]} />);
  const links = container.querySelectorAll('a');
  expect(links).toHaveLength(1);
  expect(links[0].href).toBe('https://docs.example/page');
  expect(links[0].rel).toContain('noreferrer');
  expect(links[0].rel).toContain('noopener');
  expect(container.textContent).toContain('Relevant passage');
  expect(container.textContent).toContain('Page one');
});

it('waits for consent and scopes it to one image and one URL, even while text changes', () => {
  const { rerender, container } = render(answer(
    '![Photo](https://images.example/one) ![Other](https://images.example/two)',
  ));
  expect(container.querySelector('img')).toBeNull();
  const buttons = screen.getAllByRole('button', { name: /Load image from images.example/ });
  expect(buttons).toHaveLength(2);
  fireEvent.click(buttons[0]);
  const image = screen.getByRole('img', { name: 'Photo' });
  expect(image.getAttribute('src')).toBe('https://images.example/one');
  expect(image.getAttribute('referrerpolicy')).toBe('no-referrer');
  expect(screen.getAllByRole('img')).toHaveLength(1);
  rerender(answer('![Photo](https://images.example/new)'));
  expect(container.querySelector('img')).toBeNull();
  expect(screen.getByRole('button', { name: /Load image from images.example/ })).toBeTruthy();
  rerender(answer('![Photo](https://images.example/one)'));
  expect(container.querySelector('img')).toBeNull();
});

it('does not request images in folded reasoning or put a button inside a link', () => {
  const { container } = render(<AssistantMessage blocks={[
    { type: 'thought', text: '![Diagram](https://images.example/diagram)' },
    { type: 'answer', text: '[![Site](https://images.example/logo)](https://docs.example/)' },
  ]} />);
  expect(container.querySelector('img')).toBeNull();
  expect(container.querySelector('details button')?.textContent).toContain('images.example');
  expect(container.querySelector('a button')).toBeNull();
  expect(screen.getByRole('link', { name: 'Site' })).toBeTruthy();
});

it('shows image descriptions even when no web destination is available', () => {
  const { container } = render(answer('![Local chart](chart.png)'));
  expect(container.textContent).toContain('Local chart');
  expect(container.querySelector('img,button,a')).toBeNull();
});
