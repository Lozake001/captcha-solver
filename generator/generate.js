const fs = require('fs');
const svgCaptcha = require('svg-captcha');

const CHUNK = 500;
const OPTIONS = { size: 5, noise: 2, color: true, background: '#f4f4f4' };

const count = parseInt(process.argv[2] || '1000', 10);
const output = process.argv[3] || 'captchas.tsv';

const file = fs.openSync(output, 'w');
let chunk = [];
for (let i = 0; i < count; i++) {
  const captcha = svgCaptcha.create(OPTIONS);
  chunk.push(`${captcha.text}\t${captcha.data}`);
  if (chunk.length === CHUNK || i === count - 1) {
    fs.writeSync(file, chunk.join('\n') + '\n');
    chunk = [];
  }
}
fs.closeSync(file);
console.log(`${count} captchas written to ${output}`);
