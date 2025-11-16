# 🔬 Complete GPT-2 Codebase Analysis
## Deep Dive into OpenAI's Original Implementation

**Repository**: `/home/user/gpt-2`
**Framework**: TensorFlow 1.12
**Purpose**: Inference-only GPT-2 implementation
**Total Code**: ~500 lines of core implementation

---

## 📊 **Codebase Statistics**

| File | Lines | Purpose | Complexity |
|------|-------|---------|------------|
| `src/encoder.py` | 118 | BPE tokenization | Medium |
| `src/model.py` | 175 | Transformer architecture | High |
| `src/sample.py` | 96 | Generation strategies | Medium |
| `src/interactive_conditional_samples.py` | 93 | CLI interface | Low |
| `src/generate_unconditional_samples.py` | 92 | Batch generation | Low |

**Total core implementation**: ~574 lines

---

## 🧩 **Component-by-Component Analysis**

### **1. Tokenizer (src/encoder.py) - 118 lines**

#### **Purpose**: Convert text ↔ token IDs using Byte Pair Encoding

#### **Key Functions**:

##### **`bytes_to_unicode()` (Lines 8-28)**
```python
@lru_cache()
def bytes_to_unicode():
    """
    Returns list of utf-8 byte and a corresponding list of unicode strings.
    """
    bs = list(range(ord("!"), ord("~")+1)) + \
         list(range(ord("¡"), ord("¬")+1)) + \
         list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8+n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))
```

**Analysis**:
- **What**: Maps 256 bytes to 256 unicode characters
- **Why**: Avoids mapping to control/whitespace characters that BPE can't handle
- **How**:
  - Takes printable ASCII/Latin-1 characters directly
  - Maps remaining bytes to unused unicode range (256-511)
- **Design choice**: Byte-level (not character-level) for robustness
- **Caching**: `@lru_cache()` - computed once, reused
- **Historical context**: Introduced in GPT-2 (2019) to handle any UTF-8 text

**Decision**: **ADR-001** - Why byte-level BPE?
- ✅ Handles any language/unicode without unknown tokens
- ✅ Vocabulary size bounded (50,257 vs millions for character-level)
- ❌ Less interpretable (tokens = byte sequences, not words)

---

##### **`get_pairs(word)` (Lines 30-40)**
```python
def get_pairs(word):
    """Return set of symbol pairs in a word."""
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs
```

**Analysis**:
- **What**: Extracts all adjacent symbol pairs
- **Why**: Core of BPE algorithm (find pairs to merge)
- **Example**:
  - Input: `('h', 'e', 'l', 'l', 'o')`
  - Output: `{('h','e'), ('e','l'), ('l','l'), ('l','o')}`
- **Complexity**: O(n) where n = word length
- **Used by**: `Encoder.bpe()` method

---

##### **`Encoder` class (Lines 42-106)**

**Class structure**:
```python
class Encoder:
    def __init__(self, encoder, bpe_merges, errors='replace'):
        self.encoder = encoder          # token → ID dict (50,257 entries)
        self.decoder = {v:k for k,v in self.encoder.items()}  # ID → token
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v:k for k, v in self.byte_encoder.items()}
        self.bpe_ranks = dict(zip(bpe_merges, range(len(bpe_merges))))
        self.cache = {}  # Memoization cache

        # Regex pattern for tokenization
        self.pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
```

**Attributes**:
- `encoder`: Vocabulary mapping (learned from training data)
- `decoder`: Inverse mapping for decoding
- `byte_encoder/decoder`: Byte-to-unicode conversion
- `bpe_ranks`: Priority of BPE merges (lower rank = merge first)
- `cache`: Stores BPE results for speed
- `pat`: Regex splits text into tokens before BPE

**Regex pattern breakdown**:
```python
r"""
's|'t|'re|'ve|'m|'ll|'d    # Contractions (don't split "don't")
| ?\p{L}+                   # Optional space + letters (words)
| ?\p{N}+                   # Optional space + numbers
| ?[^\s\p{L}\p{N}]+         # Optional space + punctuation
|\s+(?!\S)                  # Whitespace at end
|\s+                        # Other whitespace
"""
```

**Why this pattern?**
- Keeps contractions together ("don't" → don't split)
- Handles spaces consistently (space before word = part of token)
- Separates punctuation for better vocabulary usage

---

##### **`Encoder.bpe(token)` (Lines 55-94) - THE CORE ALGORITHM**

```python
def bpe(self, token):
    """Apply Byte Pair Encoding to a token."""
    if token in self.cache:
        return self.cache[token]

    word = tuple(token)
    pairs = get_pairs(word)

    if not pairs:
        return token

    while True:
        # Find pair with lowest rank (highest priority to merge)
        bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float('inf')))

        if bigram not in self.bpe_ranks:
            break  # No more merges possible

        first, second = bigram
        new_word = []
        i = 0

        # Scan through word, merging bigram occurrences
        while i < len(word):
            try:
                j = word.index(first, i)
                new_word.extend(word[i:j])
                i = j
            except:
                new_word.extend(word[i:])
                break

            if word[i] == first and i < len(word)-1 and word[i+1] == second:
                new_word.append(first+second)  # Merge!
                i += 2
            else:
                new_word.append(word[i])
                i += 1

        new_word = tuple(new_word)
        word = new_word

        if len(word) == 1:
            break
        else:
            pairs = get_pairs(word)

    word = ' '.join(word)
    self.cache[token] = word
    return word
```

**Algorithm walkthrough**:

**Example**: `token = "hello"`

1. **Initial**: `word = ('h', 'e', 'l', 'l', 'o')`
2. **Pairs**: `{('h','e'), ('e','l'), ('l','l'), ('l','o')}`
3. **Find min rank**: Suppose `('l','l')` has rank 50 (others higher)
4. **Merge**: `word = ('h', 'e', 'll', 'o')`
5. **Repeat**:
   - Pairs: `{('h','e'), ('e','ll'), ('ll','o')}`
   - Suppose `('e','ll')` has rank 100
   - Merge: `word = ('h', 'ell', 'o')`
6. **Continue** until no mergeable pairs remain
7. **Result**: `"h ell o"` (space-separated tokens)

**Why iterative merging?**
- Allows multi-level compression
- Common subwords emerge naturally
- Balances vocabulary size vs compression

**Performance optimization**:
- `self.cache`: Memoizes results (same words reused often)
- Early termination: `len(word) == 1` → fully merged

---

##### **`Encoder.encode(text)` (Lines 96-101)**

```python
def encode(self, text):
    """Convert text to token IDs."""
    bpe_tokens = []
    for token in re.findall(self.pat, text):
        # Convert token to bytes, then to unicode
        token = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
        # Apply BPE, split result, convert to IDs
        bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(' '))
    return bpe_tokens
```

**Pipeline**:
```
"Hello, world!"
  ↓ (regex split)
["Hello", ",", " world", "!"]
  ↓ (UTF-8 encode + byte_encoder)
["Hello", ",", "Ġworld", "!"]  (Ġ = space marker in unicode range)
  ↓ (BPE)
["Hell", "o", ",", "Ġworld", "!"]
  ↓ (encoder dict lookup)
[30910, 78, 11, 995, 0]
```

**Design insights**:
- **Regex first**: Prevents BPE from merging across word boundaries
- **Byte encoding**: Handles unicode robustly
- **BPE per token**: Not across entire text

---

##### **`Encoder.decode(tokens)` (Lines 103-106)**

```python
def decode(self, tokens):
    """Convert token IDs back to text."""
    text = ''.join([self.decoder[token] for token in tokens])
    text = bytearray([self.byte_decoder[c] for c in text]).decode('utf-8', errors=self.errors)
    return text
```

**Pipeline (reverse)**:
```
[30910, 78, 11, 995, 0]
  ↓ (decoder dict)
["Hell", "o", ",", "Ġworld", "!"]
  ↓ (join)
"Hello,Ġworld!"
  ↓ (byte_decoder + UTF-8 decode)
"Hello, world!"
```

**Note**: `errors='replace'` handles decoding failures gracefully

---

### **2. Model Architecture (src/model.py) - 175 lines**

#### **Purpose**: Transformer decoder implementation

#### **Key Components**:

##### **`default_hparams()` (Lines 5-12)**
```python
def default_hparams():
    return HParams(
        n_vocab=0,      # Set at runtime (50257)
        n_ctx=1024,     # Context window
        n_embd=768,     # Embedding dimension (124M model)
        n_head=12,      # Attention heads
        n_layer=12,     # Transformer layers
    )
```

**Analysis**:
- **Why 1024 context?** Computational constraint in 2019 (quadratic attention)
- **Why 768 dims?** Divisible by 12 heads (64 dim per head)
- **Why 12 heads?** Empirically optimal for this size
- **Why 12 layers?** Balances capacity vs speed

**Scaling across model sizes**:
| Model | n_layer | n_embd | n_head | Params |
|-------|---------|--------|--------|--------|
| 124M | 12 | 768 | 12 | 124M |
| 355M | 24 | 1024 | 16 | 355M |
| 774M | 36 | 1280 | 20 | 774M |
| 1558M | 48 | 1600 | 25 | 1558M |

**Pattern**: Depth scales faster than width

---

##### **`shape_list(x)` (Lines 14-18)**
```python
def shape_list(x):
    """Deal with dynamic shape in tensorflow cleanly."""
    static = x.shape.as_list()
    dynamic = tf.shape(x)
    return [dynamic[i] if s is None else s for i, s in enumerate(static)]
```

**Why needed?**
- TensorFlow has **static** shapes (compile time) and **dynamic** shapes (runtime)
- During graph construction, batch size often unknown (None)
- This function: uses static when known, dynamic when not
- **PyTorch doesn't need this** (always dynamic)

---

##### **`softmax(x, axis=-1)` (Lines 20-23)**
```python
def softmax(x, axis=-1):
    x = x - tf.reduce_max(x, axis=axis, keepdims=True)
    ex = tf.exp(x)
    return ex / tf.reduce_sum(ex, axis=axis, keepdims=True)
```

**Why custom softmax?**
- **Numerical stability**: Subtract max before exp prevents overflow
- **Standard formula**: `softmax(x) = exp(x) / sum(exp(x))`
- **Stable version**: `softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))`

**Example**:
```
x = [1000, 1001, 1002]
exp(x) = [overflow!]  ❌

x - max(x) = [-2, -1, 0]
exp(x - max) = [0.135, 0.368, 1.0]  ✅
softmax = [0.09, 0.24, 0.67]
```

---

##### **`gelu(x)` (Line 25-26) - CRITICAL ACTIVATION FUNCTION**

```python
def gelu(x):
    return 0.5*x*(1+tf.tanh(np.sqrt(2/np.pi)*(x+0.044715*tf.pow(x, 3))))
```

**GELU (Gaussian Error Linear Unit)**:
- **Formula**: `GELU(x) = x * Φ(x)` where Φ is Gaussian CDF
- **Approximation used**: Tanh-based (faster than true Gaussian)
- **Why not ReLU?** GELU is smooth, allows small negative values
- **Impact**: Better gradient flow, improved performance

**Comparison**:
```
         ReLU         GELU
x < 0:   0            ~0 (small)
x = 0:   0            0
x > 0:   x            ~x
Smooth:  No           Yes ✅
```

**Historical note**: Introduced in 2016, popularized by BERT/GPT

**Decision**: **ADR-004** - Why GELU over ReLU?

---

##### **`norm(x, scope, axis=-1, epsilon=1e-5)` (Lines 28-38)**

```python
def norm(x, scope, *, axis=-1, epsilon=1e-5):
    """Layer normalization: mean=0, std=1, then affine transform."""
    with tf.variable_scope(scope):
        n_state = x.shape[-1].value
        g = tf.get_variable('g', [n_state], initializer=tf.constant_initializer(1))
        b = tf.get_variable('b', [n_state], initializer=tf.constant_initializer(0))
        u = tf.reduce_mean(x, axis=axis, keepdims=True)
        s = tf.reduce_mean(tf.square(x-u), axis=axis, keepdims=True)
        x = (x - u) * tf.rsqrt(s + epsilon)
        x = x*g + b
        return x
```

**Layer Normalization**:
1. **Normalize**: `x_norm = (x - mean) / sqrt(variance + ε)`
2. **Affine**: `y = g * x_norm + b` (learnable scale/shift)

**Why Layer Norm (not Batch Norm)?**
| Aspect | Batch Norm | Layer Norm |
|--------|-----------|------------|
| Normalize over | Batch dimension | Feature dimension |
| Inference | Needs running stats | No extra state ✅ |
| Batch size | Requires large batches | Works with batch=1 ✅ |
| RNNs/Transformers | Doesn't work well | Perfect ✅ |

**Parameters**:
- `g`: Scale (initialized to 1)
- `b`: Bias (initialized to 0)
- Both learned during training

**Decision**: **ADR-003** - Why Layer Norm?

---

##### **`conv1d(x, scope, nf)` (Lines 50-56) - MISLEADING NAME!**

```python
def conv1d(x, scope, nf, *, w_init_stdev=0.02):
    with tf.variable_scope(scope):
        *start, nx = shape_list(x)
        w = tf.get_variable('w', [1, nx, nf], initializer=tf.random_normal_initializer(stddev=w_init_stdev))
        b = tf.get_variable('b', [nf], initializer=tf.constant_initializer(0))
        c = tf.reshape(tf.matmul(tf.reshape(x, [-1, nx]), tf.reshape(w, [-1, nf]))+b, start+[nf])
        return c
```

**IMPORTANT**: This is **NOT a convolution**! It's a **dense/linear layer**.

**What it actually does**:
```
Input:  x of shape [batch, seq_len, nx]
Weight: w of shape [nx, nf]
Output: y of shape [batch, seq_len, nf]

Operation: y[i,j,:] = x[i,j,:] @ w + b
```

**Why called "conv1d"?**
- Historical: Can be implemented as 1D convolution with kernel size 1
- Really: It's a linear projection applied to each position independently
- **Modern name**: "position-wise feed-forward" or just "linear"

**Used for**:
- Attention projections (Q, K, V)
- MLP layers
- Output projection

---

##### **`attention_mask(nd, ns, dtype)` (Lines 58-66) - CAUSAL MASKING**

```python
def attention_mask(nd, ns, *, dtype):
    """1's in the lower triangle, counting from the lower right corner."""
    i = tf.range(nd)[:,None]  # [[0], [1], [2], ...]
    j = tf.range(ns)          # [0, 1, 2, ...]
    m = i >= j - ns + nd      # Broadcast comparison
    return tf.cast(m, dtype)
```

**What it creates** (example: nd=4, ns=4):
```
     j=0  j=1  j=2  j=3
i=0  [1    0    0    0]   ← Position 0 can see only itself
i=1  [1    1    0    0]   ← Position 1 can see 0,1
i=2  [1    1    1    0]   ← Position 2 can see 0,1,2
i=3  [1    1    1    1]   ← Position 3 can see 0,1,2,3
```

**Why lower triangular?**
- **Causal language modeling**: Token i can't see tokens j > i (future)
- **Prevents cheating**: Model can't use future context to predict current token
- **Autoregressive**: Each token depends only on previous tokens

**With caching** (nd=1, ns=5):
```
     Past tokens →  New
     j=0  j=1  j=2  j=3  j=4
i=0  [1    1    1    1    1]   ← New token sees all past
```

**Decision**: **ADR-007** - Why causal masking?

---

##### **`attn(x, scope, n_state, past, hparams)` (Lines 69-112) - THE HEART**

**Most complex function - let's break it down:**

```python
def attn(x, scope, n_state, *, past, hparams):
    # x: [batch, seq_len, n_embd]
    # Returns: attention output + present (for caching)
```

**Helper functions**:

1. **`split_heads(x)`** (Lines 75-77):
```python
def split_heads(x):
    # [batch, seq, features] → [batch, heads, seq, features/heads]
    return tf.transpose(split_states(x, hparams.n_head), [0, 2, 1, 3])
```
**Why split?** Multi-head attention processes different "heads" in parallel.

**Example** (12 heads, 768 dims):
```
[batch, seq, 768]
  → [batch, seq, 12, 64]  (split_states)
  → [batch, 12, seq, 64]  (transpose)
```

2. **`merge_heads(x)`** (Lines 79-81):
```python
def merge_heads(x):
    # Reverse of split_heads
    return merge_states(tf.transpose(x, [0, 2, 1, 3]))
```

3. **`mask_attn_weights(w)`** (Lines 83-89):
```python
def mask_attn_weights(w):
    # w: [batch, heads, dst_seq, src_seq]
    _, _, nd, ns = shape_list(w)
    b = attention_mask(nd, ns, dtype=w.dtype)
    b = tf.reshape(b, [1, 1, nd, ns])
    w = w*b - tf.cast(1e10, w.dtype)*(1-b)  # Set masked positions to -inf
    return w
```
**Why -1e10?** After softmax, exp(-1e10) ≈ 0 (masked positions ignored)

4. **`multihead_attn(q, k, v)`** (Lines 91-99) - **CORE ATTENTION**:
```python
def multihead_attn(q, k, v):
    # q, k, v: [batch, heads, seq, features]
    w = tf.matmul(q, k, transpose_b=True)      # [batch, heads, seq_q, seq_k]
    w = w * tf.rsqrt(tf.cast(v.shape[-1].value, w.dtype))  # Scale by 1/sqrt(d_k)
    w = mask_attn_weights(w)                   # Apply causal mask
    w = softmax(w)                             # Normalize to probabilities
    a = tf.matmul(w, v)                        # Weighted sum of values
    return a
```

**Attention formula**:
```
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
```

**Why scale by sqrt(d_k)?**
- Without scaling: Dot products grow large for high dimensions
- Large values → softmax saturates → small gradients
- Scaling: Keeps variance stable

**Main attention flow**:

```python
with tf.variable_scope(scope):
    # 1. Project to Q, K, V
    c = conv1d(x, 'c_attn', n_state*3)  # [batch, seq, 768*3]
    q, k, v = map(split_heads, tf.split(c, 3, axis=2))

    # 2. Cache current K, V for next generation step
    present = tf.stack([k, v], axis=1)  # [batch, 2, heads, seq, features]

    # 3. Concatenate with past K, V (if caching)
    if past is not None:
        pk, pv = tf.unstack(past, axis=1)
        k = tf.concat([pk, k], axis=-2)  # Prepend past keys
        v = tf.concat([pv, v], axis=-2)  # Prepend past values

    # 4. Multi-head attention
    a = multihead_attn(q, k, v)

    # 5. Merge heads and project back
    a = merge_heads(a)
    a = conv1d(a, 'c_proj', n_state)

    return a, present
```

**KV Caching explanation**:

**Without caching** (naive):
```
Step 1: Q1 attends to K1, V1
Step 2: Q2 attends to K1, K2, V1, V2  ← Recompute K1, V1!
Step 3: Q3 attends to K1, K2, K3, V1, V2, V3  ← Recompute K1, K2, V1, V2!
```

**With caching**:
```
Step 1: Q1 attends to K1, V1 → Save (K1, V1)
Step 2: Q2 attends to [cached K1, new K2], [cached V1, new V2]
Step 3: Q3 attends to [cached K1, K2, new K3], [cached V1, V2, new V3]
```

**Speedup**: ~10x for generation!

**Decision**: **ADR-008** - Why multi-head attention?
**Decision**: **ADR-010** - Why KV caching?

---

##### **`mlp(x, scope, n_state, hparams)` (Lines 115-120)**

```python
def mlp(x, scope, n_state, *, hparams):
    with tf.variable_scope(scope):
        nx = x.shape[-1].value  # 768
        h = gelu(conv1d(x, 'c_fc', n_state))    # Expand to 3072 (4x)
        h2 = conv1d(h, 'c_proj', nx)            # Project back to 768
        return h2
```

**MLP (Feed-Forward Network)**:
```
Input: [batch, seq, 768]
  ↓ Linear (768 → 3072)
  ↓ GELU
  ↓ Linear (3072 → 768)
Output: [batch, seq, 768]
```

**Why 4x expansion?**
- Empirical finding from Transformer paper
- Gives network more "computation space"
- Balances parameter count vs capacity

**Position-wise**:
- Applied independently to each position
- Same for all positions (shared weights)

---

##### **`block(x, scope, past, hparams)` (Lines 123-130)**

```python
def block(x, scope, *, past, hparams):
    with tf.variable_scope(scope):
        nx = x.shape[-1].value
        a, present = attn(norm(x, 'ln_1'), 'attn', nx, past=past, hparams=hparams)
        x = x + a  # Residual connection
        m = mlp(norm(x, 'ln_2'), 'mlp', nx*4, hparams=hparams)
        x = x + m  # Residual connection
        return x, present
```

**Transformer block architecture**:
```
Input x
  ↓
LayerNorm → Attention → Add (x + attn)
  ↓
LayerNorm → MLP → Add (x + mlp)
  ↓
Output x
```

**Pre-LN vs Post-LN**:

**GPT-2 uses Pre-LN** (LayerNorm before sublayer):
```
x → LN → Attn → Add
```

**Original Transformer used Post-LN** (LayerNorm after):
```
x → Attn → Add → LN
```

**Why Pre-LN?**
- Better training stability
- Allows deeper models without warmup
- Gradients flow more smoothly

**Residual connections**:
- `x = x + a`: Shortcut path for gradients
- Prevents vanishing gradients in deep networks
- Each layer refines representation (doesn't replace it)

**Decision**: **ADR-009** - Why residual connections?

---

##### **`model(hparams, X, past, scope, reuse)` (Lines 147-174) - FULL MODEL**

```python
def model(hparams, X, past=None, scope='model', reuse=False):
    with tf.variable_scope(scope, reuse=reuse):
        results = {}
        batch, sequence = shape_list(X)

        # 1. Token + Position Embeddings
        wpe = tf.get_variable('wpe', [hparams.n_ctx, hparams.n_embd],
                             initializer=tf.random_normal_initializer(stddev=0.01))
        wte = tf.get_variable('wte', [hparams.n_vocab, hparams.n_embd],
                             initializer=tf.random_normal_initializer(stddev=0.02))
        past_length = 0 if past is None else tf.shape(past)[-2]
        h = tf.gather(wte, X) + tf.gather(wpe, positions_for(X, past_length))

        # 2. Stack Transformer Blocks
        presents = []
        pasts = tf.unstack(past, axis=1) if past is not None else [None] * hparams.n_layer
        assert len(pasts) == hparams.n_layer
        for layer, past in enumerate(pasts):
            h, present = block(h, 'h%d' % layer, past=past, hparams=hparams)
            presents.append(present)
        results['present'] = tf.stack(presents, axis=1)

        # 3. Final LayerNorm
        h = norm(h, 'ln_f')

        # 4. Output Projection (Language Modeling Head)
        h_flat = tf.reshape(h, [batch*sequence, hparams.n_embd])
        logits = tf.matmul(h_flat, wte, transpose_b=True)  # Tied embeddings!
        logits = tf.reshape(logits, [batch, sequence, hparams.n_vocab])
        results['logits'] = logits

        return results
```

**Full forward pass**:

1. **Embeddings** (Lines 152-157):
```python
wpe = positional_embeddings[1024, 768]
wte = token_embeddings[50257, 768]

# Look up embeddings
token_emb = wte[X]        # [batch, seq, 768]
pos_emb = wpe[positions]  # [batch, seq, 768]
h = token_emb + pos_emb   # [batch, seq, 768]
```

**Why add?** Combines "what token" + "where in sequence"

2. **Transformer stack** (Lines 160-166):
```python
for layer in range(12):
    h, present = block(h, past=pasts[layer])
    presents.append(present)
```
**Progressive refinement**: Each layer adds understanding

3. **Final norm** (Line 167):
```python
h = norm(h, 'ln_f')  # Stabilize before output
```

4. **Tied embeddings** (Lines 170-171):
```python
logits = h @ wte^T  # Reuse input embedding matrix as output!
```

**Why tie embeddings?**
- Reduces parameters (50257 * 768 = 38M params saved)
- Theoretical: Input/output share semantic space
- Empirical: Works well in practice

**Decision**: **ADR-006** - Why tied embeddings?

---

### **3. Sampling (src/sample.py) - 96 lines**

#### **Purpose**: Text generation strategies

##### **`top_k_logits(logits, k)` (Lines 5-22)**

```python
def top_k_logits(logits, k):
    if k == 0:
        return logits  # No truncation

    def _top_k():
        values, _ = tf.nn.top_k(logits, k=k)
        min_values = values[:, -1, tf.newaxis]
        return tf.where(
            logits < min_values,
            tf.ones_like(logits, dtype=logits.dtype) * -1e10,
            logits,
        )

    return tf.cond(
       tf.equal(k, 0),
       lambda: logits,
       lambda: _top_k(),
    )
```

**Top-K Sampling**:
1. Find top K logits
2. Set all others to -infinity
3. Sample from remaining K tokens

**Example** (K=3):
```
Original logits: [0.1, 0.5, 0.2, 0.8, 0.3, 0.1, ...]
                           ↓ top_k
After filtering:  [-∞,  0.5, -∞,  0.8, 0.3, -∞, ...]
                           ↓ softmax
Probabilities:   [0,   0.27, 0,  0.52, 0.21, 0, ...]
```

**Why K=40?** Empirically good default (balances quality/diversity)

**Decision**: **ADR-011** - Why top-k sampling?

---

##### **`top_p_logits(logits, p)` (Lines 25-40) - NUCLEUS SAMPLING**

```python
def top_p_logits(logits, p):
    """Nucleus sampling"""
    batch, _ = logits.shape.as_list()
    sorted_logits = tf.sort(logits, direction='DESCENDING', axis=-1)
    cumulative_probs = tf.cumsum(tf.nn.softmax(sorted_logits, axis=-1), axis=-1)

    # Find cutoff: smallest K where cumulative prob >= p
    indices = tf.stack([
        tf.range(0, batch),
        tf.maximum(tf.reduce_sum(tf.cast(cumulative_probs <= p, tf.int32), axis=-1) - 1, 0),
    ], axis=-1)
    min_values = tf.gather_nd(sorted_logits, indices)

    return tf.where(
        logits < min_values,
        tf.ones_like(logits) * -1e10,
        logits,
    )
```

**Top-P (Nucleus) Sampling**:
1. Sort logits
2. Compute cumulative probabilities
3. Find smallest set with cumulative prob >= p
4. Sample from that set

**Example** (P=0.9):
```
Tokens:       A      B      C      D      E      F
Probs:      [0.4,  0.3,  0.15,  0.10,  0.03,  0.02]
Cumulative: [0.4,  0.7,  0.85,  0.95,  0.98,  1.0]
                                  ↑ First >= 0.9
Keep:       [✓,    ✓,    ✓,     ✓,     ✗,     ✗]
```

**Top-K vs Top-P**:
| Aspect | Top-K | Top-P |
|--------|-------|-------|
| Cutoff | Fixed K tokens | Variable (depends on distribution) |
| Flat distribution | Keeps K (may be too many) | Keeps many (adaptive) ✅ |
| Peaked distribution | Keeps K (may be too few) | Keeps few (adaptive) ✅ |

**Why P=0.9?** Covers most probability mass while filtering noise

---

##### **`sample_sequence()` (Lines 43-95) - GENERATION LOOP**

```python
def sample_sequence(*, hparams, length, start_token=None, batch_size=None,
                    context=None, temperature=1, top_k=0, top_p=1):
    if start_token is None:
        assert context is not None
    else:
        assert context is None
        context = tf.fill([batch_size, 1], start_token)

    def step(hparams, tokens, past=None):
        lm_output = model.model(hparams=hparams, X=tokens, past=past, reuse=tf.AUTO_REUSE)
        logits = lm_output['logits'][:, :, :hparams.n_vocab]
        presents = lm_output['present']
        presents.set_shape(model.past_shape(hparams=hparams, batch_size=batch_size))
        return {'logits': logits, 'presents': presents}

    with tf.name_scope('sample_sequence'):
        def body(past, prev, output):
            next_outputs = step(hparams, prev, past=past)
            logits = next_outputs['logits'][:, -1, :]  / tf.to_float(temperature)
            logits = top_k_logits(logits, k=top_k)
            logits = top_p_logits(logits, p=top_p)
            samples = tf.multinomial(logits, num_samples=1, output_dtype=tf.int32)
            return [
                next_outputs['presents'] if past is None else tf.concat([past, next_outputs['presents']], axis=-2),
                samples,
                tf.concat([output, samples], axis=1)
            ]

        past, prev, output = body(None, context, context)

        _, _, tokens = tf.while_loop(
            cond=lambda *args: True,
            body=body,
            maximum_iterations=length - 1,
            loop_vars=[past, prev, output],
            shape_invariants=[
                tf.TensorShape(model.past_shape(hparams=hparams, batch_size=batch_size)),
                tf.TensorShape([batch_size, None]),
                tf.TensorShape([batch_size, None]),
            ],
            back_prop=False,
        )

        return tokens
```

**Generation loop**:
```
Step 0: context = [1, 2, 3]
  ↓ model forward
  logits for position 3
  ↓ temperature / top_k / top_p
  ↓ sample
  token 4

Step 1: prev = [4], past = [K, V for 1,2,3]
  ↓ model forward (only token 4, with cached K,V)
  logits for position 4
  ↓ sample
  token 5

Step 2: prev = [5], past = [K, V for 1,2,3,4]
  ↓ ...

Continue for `length` steps
```

**Temperature**:
```python
logits = logits / temperature
```
- **T > 1**: Flattens distribution (more random)
- **T = 1**: Normal distribution
- **T < 1**: Sharpens distribution (more confident)
- **T → 0**: Greedy (argmax)

**Example**:
```
Original logits: [1.0, 2.0, 3.0]
T=1:   probs = [0.09, 0.24, 0.67]  (normal)
T=2:   probs = [0.16, 0.31, 0.53]  (flatter)
T=0.5: probs = [0.02, 0.12, 0.86]  (sharper)
```

---

### **4. Interactive Script (src/interactive_conditional_samples.py) - 93 lines**

**Purpose**: CLI for text generation

**Key flow**:

1. **Load model** (Lines 47-70):
```python
enc = encoder.get_encoder(model_name, models_dir)
hparams = model.default_hparams()
with open(os.path.join(models_dir, model_name, 'hparams.json')) as f:
    hparams.override_from_dict(json.load(f))

with tf.Session(graph=tf.Graph()) as sess:
    context = tf.placeholder(tf.int32, [batch_size, None])
    output = sample.sample_sequence(
        hparams=hparams, length=length, context=context,
        batch_size=batch_size, temperature=temperature, top_k=top_k, top_p=top_p
    )

    saver = tf.train.Saver()
    ckpt = tf.train.latest_checkpoint(os.path.join(models_dir, model_name))
    saver.restore(sess, ckpt)
```

**TensorFlow 1.x pattern**:
- Build graph (define operations)
- Create session
- Restore checkpoint
- Run session (execute graph)

2. **Interactive loop** (Lines 72-88):
```python
while True:
    raw_text = input("Model prompt >>> ")
    context_tokens = enc.encode(raw_text)

    for _ in range(nsamples // batch_size):
        out = sess.run(output, feed_dict={
            context: [context_tokens for _ in range(batch_size)]
        })[:, len(context_tokens):]

        for i in range(batch_size):
            text = enc.decode(out[i])
            print("=" * 40 + " SAMPLE " + str(generated) + " " + "=" * 40)
            print(text)
```

**Feed dict**:
- TensorFlow 1.x way to provide input
- Maps placeholder → actual data

---

## 🎓 **Key Learnings from This Codebase**

### **Design Patterns**

1. **Modularity**: Clean separation (tokenizer, model, sampling)
2. **Caching**: KV caching for 10x speedup
3. **Flexibility**: Multiple model sizes with same code
4. **Simplicity**: Inference-only (no training complexity)

### **TensorFlow 1.x vs PyTorch**

| Aspect | TensorFlow 1.x | PyTorch (Modern) |
|--------|----------------|------------------|
| Execution | Static graph (define → run) | Dynamic graph (run directly) |
| Debugging | Hard (no intermediate values) | Easy (print anywhere) |
| API | Verbose (`tf.variable_scope`, etc.) | Clean (classes, methods) |
| Shape handling | Static + dynamic (complex) | Always dynamic (simple) |
| Session | Required | Not needed |
| Popularity (2025) | Legacy | Standard ✅ |

### **Why Reimplement in PyTorch?**

1. **Learning**: Understand by building
2. **Modernization**: PyTorch is current standard
3. **Readability**: Cleaner code for education
4. **Debugging**: Easier to inspect/modify
5. **Extensibility**: Add features (training, etc.)

---

## 🚀 **Next Steps**

Using this analysis, we'll now:

1. Create `mini-gpt2/` project
2. Implement Phase 1: BPE Tokenizer (PyTorch)
3. Document decisions in ADRs
4. Build up to full GPT-2 from scratch

**Total estimated implementation**: ~1500 lines PyTorch (vs ~500 TensorFlow)
- More verbose but more readable
- Better documented
- Includes training code (optional)

---

**Ready to start building!** 🎓
