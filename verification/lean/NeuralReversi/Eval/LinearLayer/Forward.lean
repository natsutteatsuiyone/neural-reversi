module
public import NeuralReversi.Eval.LinearLayer.Layout
public import NeuralReversi.Eval.LinearLayer.Dot

@[expose] public section

namespace NeuralReversi.Eval.LinearLayer

def biasPrefix {α : Type} (count : Nat) (biases : List α) : List α :=
  biases.take count

def BiasPrefixContract : Prop :=
  ∀ (α : Type) (count : Nat) (biases : List α), count ≤ biases.length →
    (biasPrefix count biases).length = count ∧
      ∀ i, i < count → (biasPrefix count biases)[i]? = biases[i]?

theorem biasPrefixContract_proven : BiasPrefixContract := by
  intro α count biases fits
  unfold biasPrefix
  exact ⟨by rw [List.length_take, Nat.min_eq_left fits],
    fun _ hi => by rw [List.getElem?_take, ite_eq_left hi]⟩

def loadedWeight (inputs chunks outputs : Nat) (disk : Nat → Int) (slot : Nat) : Int :=
  let chunk := slot / 4 / outputs
  let row := slot / 4 % outputs
  let lane := slot % 4
  if 4 * chunk + lane < inputs then disk (diskSlot chunks row chunk lane) else 0

private theorem loadedPackedWeight (inputs chunks outputs : Nat) (disk : Nat → Int)
    (chunk row lane : Nat) (rowOk : row < outputs) (laneOk : lane < 4) :
    loadedWeight inputs chunks outputs disk (packedSlot outputs chunk row lane) =
      if 4 * chunk + lane < inputs then disk (diskSlot chunks row chunk lane) else 0 := by
  obtain ⟨hc, hr, hl⟩ := packedSlotsContract_proven.2 outputs chunk row lane rowOk laneOk
  unfold loadedWeight
  rw [hc, hr, hl]

private theorem diskRowColumn (chunks row chunk lane : Nat) :
    diskSlot chunks row chunk lane = row * (4 * chunks) + (4 * chunk + lane) := by
  simp only [diskSlot, Nat.add_mul, Nat.mul_assoc]
  rw [Nat.mul_comm 4 chunks, Nat.mul_comm 4 chunk, Nat.add_assoc]

def LoadedWeightsContract : Prop :=
  ∀ inputs chunks outputs disk chunk row lane,
    chunk < chunks → row < outputs → lane < 4 →
    let raw := diskSlot chunks row chunk lane
    let slot := rustWeightIndex raw (4 * chunks) outputs
    loadedWeight inputs chunks outputs disk slot =
      if raw % (4 * chunks) < inputs then disk raw else 0

theorem loadedWeightsContract_proven : LoadedWeightsContract := by
  intro inputs chunks outputs disk chunk row lane chunkOk rowOk laneOk
  dsimp
  rw [weightLayoutContract_proven chunks outputs row chunk lane chunkOk laneOk,
    loadedPackedWeight inputs chunks outputs disk chunk row lane rowOk laneOk]
  have col : diskSlot chunks row chunk lane % (4 * chunks) = 4 * chunk + lane := by
    have h : 4 * chunk + lane < 4 * chunks := by omega
    rw [diskRowColumn, Nat.mul_comm row (4 * chunks), Nat.mul_add_mod, Nat.mod_eq_of_lt h]
  rw [col]

inductive DotKernel where
  | mixed
  | x86Emulated
  | sdot
  | widened

def kernelDot : DotKernel → (Nat → Int) → (Nat → Int) → Int
  | .mixed => byteDot
  | .x86Emulated => x86EmulatedDot
  | .sdot => sdotEmulatedDot
  | .widened => widenedDot

def sumPrefix (f : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => sumPrefix f n + f n

private theorem sumPrefix_zeroTail (f : Nat → Int) (n m : Nat)
    (hle : n ≤ m) (hz : ∀ i, n ≤ i → f i = 0) :
    sumPrefix f m = sumPrefix f n := by
  induction m with
  | zero =>
    have : n = 0 := by omega
    rw [this]
  | succ m ih =>
    by_cases heq : n = m + 1
    · rw [heq]
    · rw [sumPrefix, ih (by omega), hz m (by omega), Int.add_zero]

theorem sumPrefix_congr (n : Nat) (f g : Nat → Int)
    (h : ∀ i, i < n → f i = g i) : sumPrefix f n = sumPrefix g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumPrefix, sumPrefix, ih (fun i hi => h i (by omega)), h n (by omega)]

private theorem chunkedSum (f : Nat → Int) (chunks : Nat) :
    sumPrefix (fun chunk => byteDot (fun lane => f (4 * chunk + lane)) (fun _ => 1)) chunks =
      sumPrefix f (4 * chunks) := by
  induction chunks with
  | zero => rfl
  | succ chunks ih =>
    rw [sumPrefix, ih]
    have h : 4 * (chunks + 1) = 4 * chunks + 1 + 1 + 1 + 1 := by omega
    rw [h, sumPrefix, sumPrefix, sumPrefix, sumPrefix]
    unfold byteDot
    simp only [Int.mul_one]
    rw [show 4 * chunks + 0 = 4 * chunks by omega,
      show 4 * chunks + 2 = 4 * chunks + 1 + 1 by omega,
      show 4 * chunks + 3 = 4 * chunks + 1 + 1 + 1 by omega]
    omega

def simdForward (kernel : DotKernel) (inputs chunks outputs processed row : Nat)
    (bias : Int) (input disk : Nat → Int) : BitVec 32 :=
  BitVec.ofInt 32 (bias + sumPrefix (fun chunk =>
    kernelDot kernel (fun lane => input (4 * chunk + lane))
      (fun lane => loadedWeight inputs chunks outputs disk (packedSlot outputs chunk row lane)))
    processed)

def scalarForward (inputs chunks row : Nat) (bias : Int) (input disk : Nat → Int) : BitVec 32 :=
  BitVec.ofInt 32 (bias + sumPrefix (fun i => input i * disk (row * (4 * chunks) + i)) inputs)

def DenseForwardContract : Prop :=
  ∀ kernel inputs chunks outputs processed row bias (input disk : Nat → Int),
    row < outputs → processed ≤ chunks → inputs ≤ 4 * processed →
    (∀ i, i < 4 * processed → 0 ≤ input i ∧ input i ≤ 255) →
    (∀ i, i < 4 * chunks * outputs → -128 ≤ disk i ∧ disk i ≤ 127) →
    simdForward kernel inputs chunks outputs processed row bias input disk =
      scalarForward inputs chunks row bias input disk

theorem denseForwardContract_proven : DenseForwardContract := by
  intro kernel inputs chunks outputs processed row bias input disk rowOk procOk inOk ha hb
  let paddedTerm (i : Nat) :=
    if i < inputs then input i * disk (row * (4 * chunks) + i) else 0
  have paddedTerm_def (i : Nat) :
      paddedTerm i = if i < inputs then input i * disk (row * (4 * chunks) + i) else 0 := rfl
  unfold simdForward scalarForward
  congr 2
  calc
    _ = sumPrefix
        (fun chunk => byteDot (fun lane => paddedTerm (4 * chunk + lane)) (fun _ => 1))
        processed := by
      apply sumPrefix_congr
      intro chunk hc
      let w (lane : Nat) :=
        loadedWeight inputs chunks outputs disk (packedSlot outputs chunk row lane)
      have weight (lane : Nat) (hl : lane < 4) :
          w lane = if 4 * chunk + lane < inputs then disk (diskSlot chunks row chunk lane) else 0 := by
        exact loadedPackedWeight inputs chunks outputs disk chunk row lane rowOk hl
      have inputOk lane (hl : lane < 4) := ha (4 * chunk + lane) (by omega)
      have weightOk (lane : Nat) (hl : lane < 4) : -128 ≤ w lane ∧ w lane ≤ 127 := by
        rw [weight lane hl]
        split
        · apply hb
          rw [diskRowColumn]
          have h := Nat.mul_le_mul_right (4 * chunks) (show row + 1 ≤ outputs by omega)
          rw [Nat.add_one_mul, Nat.mul_comm outputs] at h
          omega
        · decide
      have hw := mixedDotContract_proven _ _ inputOk weightOk
      have hkernel : kernelDot kernel (fun lane => input (4 * chunk + lane)) w =
          byteDot (fun lane => input (4 * chunk + lane)) w := by
        cases kernel
        · rfl
        · exact hw.1
        · exact hw.2.1
        · exact hw.2.2.1
      have term (lane : Nat) (hl : lane < 4) :
          input (4 * chunk + lane) * w lane = paddedTerm (4 * chunk + lane) := by
        rw [weight lane hl, diskRowColumn, paddedTerm_def]
        split <;> simp_all
      change kernelDot kernel _ w = _
      rw [hkernel]
      unfold byteDot
      simp only [Int.mul_one, term 0 (by decide), term 1 (by decide), term 2 (by decide),
        term 3 (by decide)]
    _ = sumPrefix paddedTerm (4 * processed) := chunkedSum paddedTerm processed
    _ = sumPrefix paddedTerm inputs :=
      sumPrefix_zeroTail paddedTerm inputs (4 * processed) inOk (fun _ hi => ite_eq_right (by omega))
    _ = _ := sumPrefix_congr inputs _ _ (fun _ hi => ite_eq_left hi)

abbrev Word := BitVec 32

def reduce : List Word → Word
  | [] => 0
  | word :: words => word + reduce words

private theorem reduce_modify (words : List Word) (lane : Nat) (delta : Word)
    (inBounds : lane < words.length) :
    reduce (words.modify lane (· + delta)) = reduce words + delta := by
  induction words generalizing lane with
  | nil => simp at inBounds
  | cons word words ih =>
    cases lane with
    | zero =>
      simp [List.modify, reduce, BitVec.add_assoc, BitVec.add_comm delta]
    | succ lane =>
      have h : lane < words.length := by simpa using inBounds
      change word + reduce (words.modify lane (· + delta)) = (word + reduce words) + delta
      rw [ih lane h, BitVec.add_assoc]

def partialLane (processed unroll chunk : Nat) : Nat :=
  if chunk < processed / unroll * unroll then chunk % unroll else 0

def partials (processed unroll : Nat) (delta : Nat → Word) : Nat → List Word
  | 0 => List.replicate unroll 0
  | chunk + 1 => (partials processed unroll delta chunk).modify
      (partialLane processed unroll chunk) (· + delta chunk)

private theorem partials_length (processed unroll : Nat) (delta : Nat → Word) (n : Nat) :
    (partials processed unroll delta n).length = unroll := by
  induction n with
  | zero => simp [partials]
  | succ n ih => simp [partials, List.length_modify, ih]

private theorem reduce_zeros (n : Nat) : reduce (List.replicate n 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ, reduce, ih]
    rfl

def PartialReductionContract : Prop :=
  ∀ processed unroll (delta : Nat → Int) (bias : Int),
    0 < unroll →
    BitVec.ofInt 32 bias +
        reduce (partials processed unroll (fun i => BitVec.ofInt 32 (delta i)) processed) =
      BitVec.ofInt 32 (bias + sumPrefix delta processed)

theorem partialReductionContract_proven : PartialReductionContract := by
  intro processed unroll delta bias positive
  have laneBound (chunk : Nat) : partialLane processed unroll chunk < unroll := by
    unfold partialLane
    split
    · exact Nat.mod_lt _ positive
    · exact positive
  have sums (n : Nat) :
      reduce (partials processed unroll (fun i => BitVec.ofInt 32 (delta i)) n) =
        BitVec.ofInt 32 (sumPrefix delta n) := by
    induction n with
    | zero =>
      rw [partials, reduce_zeros, sumPrefix]
      rfl
    | succ n ih =>
      rw [partials, reduce_modify _ _ _ (by simpa only [partials_length] using laneBound n),
        ih, sumPrefix, BitVec.ofInt_add]
  rw [sums, BitVec.ofInt_add]

theorem sumPrefix_split (f : Nat → Int) (offset count : Nat) :
    sumPrefix f (offset + count) = sumPrefix f offset + sumPrefix (fun i => f (offset + i)) count := by
  induction count with
  | zero => simp [sumPrefix]
  | succ count ih =>
    rw [← Nat.add_assoc, sumPrefix, ih, sumPrefix]
    omega

theorem sumPrefix_eq_sum (f : Nat → Int) (n : Nat) : sumPrefix f n = ((List.range n).map f).sum := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumPrefix, ih, List.range_succ, List.map_append, List.sum_append]; simp

private theorem intSum_perm {xs ys : List Int} (h : xs.Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp only [List.sum_cons, ih]
  | swap x y l => simp only [List.sum_cons]; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-- A sum read through a permutation of its index range is the sum itself. -/
theorem sumPrefix_perm (g : Nat → Int) (order : Nat → Nat) (n : Nat)
    (perm : ((List.range n).map order).Perm (List.range n)) :
    sumPrefix (fun c => g (order c)) n = sumPrefix g n := by
  rw [sumPrefix_eq_sum, sumPrefix_eq_sum]
  have composed : (List.range n).map (fun c => g (order c)) = ((List.range n).map order).map g := by
    rw [List.map_map]
    rfl
  rw [composed]
  exact intSum_perm (perm.map g)

/-- `load_with_input_order`: physical column `c` of a row holds canonical column `order c`. -/
def orderedWeight (inputs chunks outputs : Nat) (order : Nat → Nat) (disk : Nat → Int)
    (slot : Nat) : Int :=
  let chunk := slot / 4 / outputs
  let row := slot / 4 % outputs
  let lane := slot % 4
  if 4 * chunk + lane < inputs then disk (row * (4 * chunks) + order (4 * chunk + lane)) else 0

/-- The row-major matrix whose plain load is the ordered load of `disk`. -/
def reorderedDisk (chunks : Nat) (order : Nat → Nat) (disk : Nat → Int) (i : Nat) : Int :=
  disk (i / (4 * chunks) * (4 * chunks) + order (i % (4 * chunks)))

def OrderedLoadContract : Prop :=
  ∀ inputs chunks outputs (order : Nat → Nat) (disk : Nat → Int),
    (∀ slot, slot / 4 / outputs < chunks →
      orderedWeight inputs chunks outputs order disk slot =
        loadedWeight inputs chunks outputs (reorderedDisk chunks order disk) slot) ∧
    (∀ slot, orderedWeight inputs chunks outputs id disk slot =
      loadedWeight inputs chunks outputs disk slot) ∧
    (∀ row col, col < 4 * chunks →
      reorderedDisk chunks order disk (row * (4 * chunks) + col) =
        disk (row * (4 * chunks) + order col))

theorem orderedLoadContract_proven : OrderedLoadContract := by
  intro inputs chunks outputs order disk
  have position (row col : Nat) (small : col < 4 * chunks) :
      (row * (4 * chunks) + col) / (4 * chunks) = row ∧
        (row * (4 * chunks) + col) % (4 * chunks) = col := by
    rw [Nat.mul_comm row, Nat.mul_add_div (by omega), Nat.mul_add_mod, Nat.div_eq_of_lt small,
      Nat.mod_eq_of_lt small]
    exact ⟨by omega, rfl⟩
  refine ⟨?_, ?_, ?_⟩
  · intro slot inside
    unfold orderedWeight loadedWeight reorderedDisk
    dsimp only
    rw [diskRowColumn]
    have lane : slot % 4 < 4 := Nat.mod_lt _ (by decide)
    obtain ⟨row, col⟩ := position (slot / 4 % outputs) (4 * (slot / 4 / outputs) + slot % 4)
      (by omega)
    rw [row, col]
  · intro slot
    unfold orderedWeight loadedWeight
    dsimp only
    rw [diskRowColumn]
    rfl
  · intro row col small
    obtain ⟨r, c⟩ := position row col small
    unfold reorderedDisk
    rw [r, c]

/-- `compute_sdot_biases`: the bias plus `128 * Σ weights` in wrapping `i32`. -/
def sdotBias (bias : Int) (weight : Nat → Int) (count : Nat) : BitVec 32 :=
  BitVec.ofInt 32 bias + BitVec.ofInt 32 (128 * sumPrefix weight count)

/-- Signed dot products of `x ^ 0x80` started from the folded bias equal the unsigned-input row. -/
def SdotBiasContract : Prop :=
  ∀ (input weight : Nat → Int) (bias : Int) (count : Nat),
    sdotBias bias weight count +
        BitVec.ofInt 32 (sumPrefix (fun i => (input i - 128) * weight i) count) =
      BitVec.ofInt 32 (bias + sumPrefix (fun i => input i * weight i) count)

theorem sdotBiasContract_proven : SdotBiasContract := by
  intro input weight bias count
  have folded : 128 * sumPrefix weight count +
      sumPrefix (fun i => (input i - 128) * weight i) count =
      sumPrefix (fun i => input i * weight i) count := by
    induction count with
    | zero => simp [sumPrefix]
    | succ count ih =>
      rw [sumPrefix, sumPrefix, sumPrefix, Int.sub_mul]
      omega
  unfold sdotBias
  rw [← BitVec.ofInt_add, ← BitVec.ofInt_add]
  congr 1
  omega

/-- The x86 kernels selected by `pair_sums_fit_i16`: one unsplit `VPMADDUBSW` per chunk. -/
def unsaturatedForward (inputs chunks outputs processed row : Nat)
    (bias : Int) (input disk : Nat → Int) : BitVec 32 :=
  BitVec.ofInt 32 (bias + sumPrefix (fun chunk =>
    x86UnsaturatedDot (fun lane => input (4 * chunk + lane))
      (fun lane => loadedWeight inputs chunks outputs disk (packedSlot outputs chunk row lane)))
    processed)

/-- When every adjacent pair of packed weights passes `pair_sums_fit_i16`, the unsplit kernel
    computes the exact row. -/
def UnsaturatedForwardContract : Prop :=
  ∀ inputs chunks outputs processed row bias (input disk : Nat → Int),
    row < outputs → processed ≤ chunks →
    (∀ i, i < 4 * processed → 0 ≤ input i ∧ input i ≤ 255) →
    (∀ pair, pair < 2 * chunks * outputs →
      pairFits (loadedWeight inputs chunks outputs disk (2 * pair))
        (loadedWeight inputs chunks outputs disk (2 * pair + 1)) = true) →
    unsaturatedForward inputs chunks outputs processed row bias input disk =
      simdForward .mixed inputs chunks outputs processed row bias input disk

theorem unsaturatedForwardContract_proven : UnsaturatedForwardContract := by
  intro inputs chunks outputs processed row bias input disk rowOk procOk ha fits
  unfold unsaturatedForward simdForward
  congr 2
  apply sumPrefix_congr
  intro chunk hc
  have cell : chunk * outputs + row < chunks * outputs := by
    have h := Nat.mul_le_mul_right outputs (show chunk + 1 ≤ chunks by omega)
    rw [Nat.add_one_mul] at h
    omega
  have low := fits (2 * (chunk * outputs + row)) (by rw [Nat.mul_assoc]; omega)
  have high := fits (2 * (chunk * outputs + row) + 1) (by rw [Nat.mul_assoc]; omega)
  have s₀ : packedSlot outputs chunk row 0 = 2 * (2 * (chunk * outputs + row)) := by
    unfold packedSlot; omega
  have s₁ : packedSlot outputs chunk row 1 = 2 * (2 * (chunk * outputs + row)) + 1 := by
    unfold packedSlot; omega
  have s₂ : packedSlot outputs chunk row 2 = 2 * (2 * (chunk * outputs + row) + 1) := by
    unfold packedSlot; omega
  have s₃ : packedSlot outputs chunk row 3 = 2 * (2 * (chunk * outputs + row) + 1) + 1 := by
    unfold packedSlot; omega
  exact unsaturatedDotContract_proven _ _ (fun lane hl => ha (4 * chunk + lane) (by omega))
    (by rw [s₀, s₁]; exact low) (by rw [s₂, s₃]; exact high)

end NeuralReversi.Eval.LinearLayer
