import assert from 'node:assert/strict';
import { test } from 'node:test';
import { citedIds, splitAnswer, type Source } from '../src/citations.ts';

const source = (id: number): Source => ({ id, title: `Note ${id}`, passage: '...', url: null });
const sources = [source(1), source(2)];

test('markers become links to their sources', () => {
  assert.deepEqual(splitAnswer('Trained by Sidious [2].', sources), [
    { text: 'Trained by Sidious ' },
    { source: sources[1] },
    { text: '.' },
  ]);
});

test('a marker for a source that was not sent is never shown', () => {
  assert.deepEqual(splitAnswer('Trained [7] well', sources), [{ text: 'Trained ' }, { text: ' well' }]);
});

test('an answer without sources is left alone', () => {
  assert.deepEqual(splitAnswer('Trained [1].'), [{ text: 'Trained [1].' }]);
});

test('cited sources are told apart from the rest', () => {
  assert.deepEqual([...citedIds('a [2] b [2] c [9]', sources)], [2]);
});
