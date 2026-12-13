const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const context = {};
vm.runInNewContext(fs.readFileSync('src/mondegrin/templates/filter.js', 'utf8'), context);
const {aggregate, wer} = context;

const rows = [
  [1,2,[0,0,0]], [3,0,[0,0,1]], [2,1,[1,0,0]], [4,1,[0,1,1]], [1,1,[1,1,0]]
].map(([words, errors, ids]) => ({words, errors, ids}));
function select(a=[], b=[], c=[]) {
  return aggregate(rows, [3,2,2], [a,b,c].map(ids => new Set(ids)));
}

test('pooled rates and self-excluding filters', () => {
  const all = select();
  const filtered = select([0], [0]);
  assert.equal(wer(all.total), 5/11);
  assert.equal(wer(all.plots[0][2]), null);
  assert.equal(wer(all.plots[1][0]), 3/6);
  assert.deepEqual(Array.from(filtered.errors), [0]);
  assert.equal(wer(filtered.total), 2/4);
  assert.equal(wer(filtered.plots[0][1]), 1/2);
  assert.equal(wer(filtered.plots[1][1]), 1/4);
  assert.equal(wer(filtered.plots[2][1]), 0);
  assert.equal(filtered.plots[2][0].count, 1);
});

test('multi-select, reset and no matches', () => {
  assert.deepEqual(Array.from(select([0,1],[0]).errors), [0,2]);
  assert.equal(select([1],[1],[1]).total.count, 0);
  assert.deepEqual(Array.from(select().errors), [0,2,3,4]);
  assert.equal(wer(aggregate([], [], []).total), null);
});
