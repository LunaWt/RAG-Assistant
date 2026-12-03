import { createHighlighterCore, type HighlighterCore } from 'shiki/core';
import { createJavaScriptRegexEngine } from 'shiki/engine/javascript';
import bash from 'shiki/langs/bash.mjs';
import css from 'shiki/langs/css.mjs';
import html from 'shiki/langs/html.mjs';
import javascript from 'shiki/langs/javascript.mjs';
import json from 'shiki/langs/json.mjs';
import markdown from 'shiki/langs/markdown.mjs';
import python from 'shiki/langs/python.mjs';
import sql from 'shiki/langs/sql.mjs';
import typescript from 'shiki/langs/typescript.mjs';
import yaml from 'shiki/langs/yaml.mjs';
import darkPlus from 'shiki/themes/dark-plus.mjs';

export type ShikiToken = {
  content: string;
  color?: string;
  fontStyle?: number;
};

let highlighterPromise: Promise<HighlighterCore> | null = null;

function getHighlighter(): Promise<HighlighterCore> {
  if (!highlighterPromise) {
    highlighterPromise = createHighlighterCore({
      themes: [darkPlus],
      langs: [markdown, yaml, python, typescript, javascript, bash, json, sql, css, html],
      engine: createJavaScriptRegexEngine(),
    });
  }
  return highlighterPromise;
}

/**
 * Highlights Markdown (including YAML frontmatter and embedded code blocks) using VS Code's
 * TextMate grammars via Shiki's pure-JS engine. Returns token lines for safe React rendering.
 */
export async function highlightMarkdownShiki(source: string): Promise<ShikiToken[][]> {
  const highlighter = await getHighlighter();
  const { tokens } = highlighter.codeToTokens(source, {
    lang: 'markdown',
    theme: 'dark-plus',
  });
  return tokens;
}
