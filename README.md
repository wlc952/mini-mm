# mini-mm —— 迷你版 sglang-mm

约 700 行（Rust + Python），逐层对照 `sglang/rust/sglang-mm` 的 Rust 加速
图像预处理。**核心原语（解码 / 缩放 / 归一化）逐字对齐 `sglang-mm`**，
再用 PyO3 暴露给 Python。核心问题：**"Python 的图像预处理为什么要用
Rust 重写？"** 本仓库的 `examples/demo.py` 能量化回答。

## 先跑起来看结论

```bash
python3 -m venv .venv
./.venv/bin/pip install maturin numpy pillow
env VIRTUAL_ENV=$PWD/.venv PATH=$PWD/.venv/bin:$PATH maturin develop --release
env VIRTUAL_ENV=$PWD/.venv PATH=$PWD/.venv/bin:$PATH python examples/demo.py
```

参考输出（Apple Silicon，50 张 1024×768 → 384×384）：

```
[correctness] max |rust - pil| = 0.0438      PASS（残差来自 JPEG 解码器，非管线）
[single-image] rust 3.59 ms  vs  pil 6.53 ms   → 1.8×
[batch x50]   rust (rayon, 1 call) 68 ms  vs  pil 串行 327 ms   → 4.8×
```

三个要点：

1. **数值对齐是硬约束**：缩放内核目标是**与 PIL 逐位一致**——用无损
   PNG 验证，Rust 与 PIL 输出最大差为 **0.0**（JPEG 上 ~0.03 的残差来自
   `zune-jpeg` 与 `libjpeg` 的 DCT 解码差异，与缩放/归一化无关）。
2. **单张图内部也并行**：`par::for_chunks_mut` 把每一行当一个任务扇出到
   线程池，所以即便只处理一张图也用满所有核，单图即可反超 PIL。
3. **规模赢点在批处理**：`preprocess_batch` 一次 FFI 调用把整批图丢进
   rayon 池，全程在一个 `py.detach` 里。注意 **rust vs PIL 的差异是速度，
   不是 GIL**——PIL 在自己的 C 循环里同样释放 GIL。

## 和 sglang-mm 的对齐

| 环节 | mini-mm | 对应 sglang-mm | 一致性 |
|---|---|---|---|
| 解码 | `image_ops::decode_rgb` | `common/mod.rs::decode_rgb` | 逐字（含 >8-bit 拒绝） |
| 缩放 | `resize.rs` | `common/resize.rs` | 逐字（Lanczos；bicubic/aten 变体未接线） |
| 归一化 | `image_ops::normalize_rgb_f32` | `common/transforms.rs::normalize_rgb_f32` | 逐字（HWC） |
| 线程池 | `par.rs` | `common/par.rs` | 几乎原样（8 线程上限） |
| 内容哈希 | `content_hash_u64`（blake3） | 同款 | 一致 |

`preprocess` = 解码 → 缩放 → 归一化（均为上述内核），最后接一个
`hwc_to_chw` 转置输出 `[3, h, w]`——视觉编码器吃的布局。转置是 mini-mm
的便利层；`sglang-mm` 把它放在各模型族的处理器里。

## 结构对照

| mini-mm | sglang-mm | 裁掉了什么 |
|---|---|---|
| `src/fetch.rs` | `common/fetch.rs` | gzip/重定向细节、data-URI 变体 |
| `src/image_ops.rs` | `common/mod.rs` + `transforms.rs` | pad/patchify |
| `src/resize.rs` | `common/resize.rs` | bicubic/aten 变体 |
| `src/par.rs` | `common/par.rs` | —— |
| `src/python.rs` | `common` 的 python 子模块 | 逐模型的 inkling/qwen_vl 处理器 |
| `python/mini_mm/processor.py` | `multimodal/inkling/image_processing_rust.py` 的回退模式 | —— |
| `Cargo.toml` 双形态 | 同款 `crate-type = ["cdylib","rlib"]` + feature 门控 | —— |

最值得带走的设计（`sglang-mm/Cargo.toml` 注释写明，本项目复刻）：

- **一份核心，两种形态**：`cdylib` 给 Python（feature `python`），`rlib`
  给纯 Rust 消费者（`sglang-server` 以 `default-features = false` 链接，
  依赖图里没有 pyo3）。
- **`parallel` feature 单独门控**：rayon 池只有 Python 绑定构建才链。
- **`maturin` 的 `module-name = "mini_mm._core"`** 把
  `libmini_mm_core.dylib` 改名成可 import 的路径——和 sglang 用
  setuptools-rust 的 `target` 改名同一招。

## 代码看点

1. **`python.rs` 的 `py.detach(move || ...)`**：每个重计算都在里面跑，
   释放 GIL 让其他 Python 线程继续。这是 PyO3 0.29 的写法（旧名
   `allow_threads`）。闭包 `move` 捕获自有数据，编译期就杜绝了"在释放
   GIL 期间触碰 Python 对象"的错误。
2. **`preprocess` 一趟 FFI 完成 decode→resize→normalize→CHW**：Python 侧
   一次往返拿到最终 `[3, h, w]` numpy 数组，无中间跨语言拷贝。
3. **缩放内核的定点整数实现**：权重按 PIL 的 `PRECISION_BITS` 量化成
   i32，每趟过完做一次 `u8` 取整（`clip8`），这是"逐位对齐 PIL"的关键。
4. **`content_hash_u64` 用 blake3 截断 8 字节**：缓存/去重的身份标识。
   注意它和 Python 侧的 SHA-256 哈希不可互比，只保证同一路径内一致。

## 练习清单

1. **接线 bicubic / AtenU8**：`resize.rs` 的 `Resample` 已定义这两种，
   给 `resize_rgb` 加个参数暴露出去，对照 `torchvision` 的
   `resize(antialias=True)` 验证。
2. **webp/gif/bmp 解码测试**：照抄 `sglang-mm/common/mod.rs` 的
   `decodes_webp_gif_bmp`，体会"Python 路径能吃的，Rust 也必须能吃"。
3. **pad_to_grid + extract_patches**：从 `sglang-mm/common/transforms.rs`
   移植，这是 qwen_vl/inkling 切 patch 的基础。
4. **毕业项目**：照 `pipeline.rs` + `driver.rs` 的"家族产数据、driver
   管控制流"模式，加一个 `MmFamilyProcessor` trait，把结果描述成声明式
   `Tensor` + `TokenLayout`。

## 常用命令

```bash
cargo test                                  # 纯 Rust 核心（不含 python）
cargo build --features python               # 检查绑定能否编译
env VIRTUAL_ENV=$PWD/.venv PATH=$PWD/.venv/bin:$PATH maturin develop --release   # 装进 venv
env VIRTUAL_ENV=$PWD/.venv PATH=$PWD/.venv/bin:$PATH python examples/demo.py     # 正确性 + 基准
```
