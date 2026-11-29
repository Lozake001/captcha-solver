# captcha-solver

Hand-written neural network in Rust, with no ML library, that reads [svg-captcha](https://github.com/produck/svg-captcha) images (150x50, 5 characters).

99.6% of whole captchas correct on validation.

## Use

```bash
cargo build --release
./target/release/captcha-solver solve <directory or .png files>
```

## Train

```bash
cd generator && npm install
node generate.js 20000 ../data/training.tsv
node generate.js 1000 ../data/validation.tsv
cd .. && ./target/release/captcha-solver train 8
```
