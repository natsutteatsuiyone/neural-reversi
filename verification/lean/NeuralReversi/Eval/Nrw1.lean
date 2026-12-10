module

@[expose] public section

namespace NeuralReversi.Eval.Nrw1

inductive ReadError where
  | eof | invalid
deriving DecidableEq, Repr

/-- Little-endian value of a byte list. -/
def littleEndian : List Nat → Nat
  | [] => 0
  | b :: rest => b + 256 * littleEndian rest

def magic : List Nat := [78, 82, 87, 49]
def versionCrc : Nat := 0x9c7b9796

/-- `NrwReader::new`: the offset after a valid header. -/
def openReader (data : List Nat) : Except ReadError Nat :=
  if data.length < 8 then .error .eof
  else if data.take 4 ≠ magic then .error .invalid
  else if littleEndian ((data.drop 4).take 4) ≠ versionCrc then .error .invalid
  else .ok 8

/-- `NrwReader::read_section`: the payload and the offset after it. -/
def readSection (data : List Nat) (offset : Nat) : Except ReadError (List Nat × Nat) :=
  if data.length < offset + 4 then .error .eof
  else
    let byteLen := littleEndian ((data.drop offset).take 4)
    if data.length < offset + 4 + byteLen then .error .eof
    else .ok ((data.drop (offset + 4)).take byteLen, offset + 4 + byteLen)

/-- Bit `i` of the LSB-first stream. -/
def bit (data : List Nat) (i : Nat) : Nat := data.getD (i / 8) 0 / 2 ^ (i % 8) % 2

/-- Value of the `n` bits from cursor `c`, first bit least significant. -/
def window (data : List Nat) (c : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => bit data c + 2 * window data (c + 1) n

/-- `BitReader::read_bits`. A zero-width read never fails. -/
def readBits (data : List Nat) (c n : Nat) : Except ReadError (Nat × Nat) :=
  if n = 0 then .ok (0, c)
  else if 8 * data.length < c + n then .error .eof
  else .ok (window data c n, c + n)

def scanUnary (data : List Nat) : Nat → Nat → Nat → Except ReadError (Nat × Nat)
  | 0, _, _ => .error .eof
  | fuel + 1, i, q => if bit data i = 1 then .ok (q, i + 1) else scanUnary data fuel (i + 1) (q + 1)

/-- `BitReader::read_unary`: the zero run before the next set bit, which is consumed too. -/
def readUnary (data : List Nat) (c : Nat) : Except ReadError (Nat × Nat) :=
  scanUnary data (8 * data.length - c) c 0

def unzigzag (z : Nat) : Int := if z % 2 = 0 then ((z / 2 : Nat) : Int) else -((z / 2 : Nat) : Int) - 1

def zigzag (x : Int) : Nat := if 0 ≤ x then (2 * x).toNat else (-2 * x - 1).toNat

/-- Two's-complement reading of a raw `bits`-wide value. -/
def signed (bits v : Nat) : Int := if v < 2 ^ (bits - 1) then (v : Int) else (v : Int) - 2 ^ bits

structure Codec where
  modeBits : Nat
  valueBits : Nat

def i8Codec : Codec := ⟨3, 8⟩
def i16Codec : Codec := ⟨4, 16⟩

def rawMode (codec : Codec) : Nat := 2 ^ codec.modeBits - 1

def maxQuotient (codec : Codec) (k : Nat) : Nat := (2 ^ codec.valueBits - 1) / 2 ^ k

def readRaw (codec : Codec) (data : List Nat) : Nat → Nat → Except ReadError (List Int × Nat)
  | 0, c => .ok ([], c)
  | n + 1, c =>
    match readBits data c codec.valueBits with
    | .error e => .error e
    | .ok (v, c) =>
      match readRaw codec data n c with
      | .error e => .error e
      | .ok (rest, c) => .ok (signed codec.valueBits v :: rest, c)

/-- Each value reads its quotient and remainder before the overflow check, as the Rust loop does. -/
def readRice (codec : Codec) (data : List Nat) (k : Nat) :
    Nat → Nat → Except ReadError (List Int × Nat)
  | 0, c => .ok ([], c)
  | n + 1, c =>
    match readUnary data c with
    | .error e => .error e
    | .ok (q, c) =>
      match readBits data c k with
      | .error e => .error e
      | .ok (r, c) =>
        if maxQuotient codec k < q then .error .invalid
        else
          match readRice codec data k n c with
          | .error e => .error e
          | .ok (rest, c) => .ok (unzigzag (q * 2 ^ k + r) :: rest, c)

def readBlock (codec : Codec) (data : List Nat) (size c : Nat) :
    Except ReadError (List Int × Nat) :=
  match readBits data c codec.modeBits with
  | .error e => .error e
  | .ok (mode, c) =>
    if mode = 0 then .ok (List.replicate size 0, c)
    else if mode = rawMode codec then readRaw codec data size c
    else readRice codec data (mode - 1) size c

/-- Blocks of 64 values; the last block holds the remainder. -/
def decodeBlocks (codec : Codec) (data : List Nat) :
    Nat → Nat → Nat → Except ReadError (List Int × Nat)
  | 0, _, c => .ok ([], c)
  | fuel + 1, remaining, c =>
    if remaining = 0 then .ok ([], c)
    else
      match readBlock codec data (min 64 remaining) c with
      | .error e => .error e
      | .ok (values, c) =>
        match decodeBlocks codec data fuel (remaining - min 64 remaining) c with
        | .error e => .error e
        | .ok (rest, c) => .ok (values ++ rest, c)

/-- `BitReader::check_eof`: only zero padding short of a byte may remain. -/
def checkEof (data : List Nat) (c : Nat) : Except ReadError Unit :=
  let remaining := 8 * data.length - c
  if 8 ≤ remaining ∨ window data c remaining ≠ 0 then .error .invalid else .ok ()

def decode (codec : Codec) (payload : List Nat) (count : Nat) : Except ReadError (List Int) :=
  match decodeBlocks codec payload count count 0 with
  | .error e => .error e
  | .ok (values, c) =>
    match checkEof payload c with
    | .error e => .error e
    | .ok () => .ok values

def littleWords : List Nat → List Int
  | a :: b :: c :: d :: rest => signed 32 (littleEndian [a, b, c, d]) :: littleWords rest
  | _ => []

inductive Field where
  | riceI8 (count : Nat) | riceI16 (count : Nat) | rawI32 (count : Nat)

def Field.count : Field → Nat
  | .riceI8 n | .riceI16 n | .rawI32 n => n

def Field.valueBits : Field → Nat
  | .riceI8 _ => 8
  | .riceI16 _ => 16
  | .rawI32 _ => 32

def decodeField (payload : List Nat) : Field → Except ReadError (List Int)
  | .riceI8 n => decode i8Codec payload n
  | .riceI16 n => decode i16Codec payload n
  | .rawI32 n => if payload.length ≠ 4 * n then .error .invalid else .ok (littleWords payload)

def readField (data : List Nat) (offset : Nat) (field : Field) :
    Except ReadError (List Int × Nat) :=
  match readSection data offset with
  | .error e => .error e
  | .ok (payload, next) =>
    match decodeField payload field with
    | .error e => .error e
    | .ok values => .ok (values, next)

def readFields (data : List Nat) : List Field → Nat → Except ReadError (List (List Int) × Nat)
  | [], offset => .ok ([], offset)
  | field :: rest, offset =>
    match readField data offset field with
    | .error e => .error e
    | .ok (values, offset) =>
      match readFields data rest offset with
      | .error e => .error e
      | .ok (tail, offset) => .ok (values :: tail, offset)

/-- Header, the fields in order, then `NrwReader::expect_eof`. -/
def load (fields : List Field) (data : List Nat) : Except ReadError (List (List Int)) :=
  match openReader data with
  | .error e => .error e
  | .ok offset =>
    match readFields data fields offset with
    | .error e => .error e
    | .ok (values, offset) => if offset ≠ data.length then .error .invalid else .ok values

def inputRows : Nat := 927288

/-- `Network::from_bytes`: the shared table, six phase tables, then sixty layer stacks. -/
def mainFields : List Field :=
  [.riceI16 32, .riceI8 (inputRows * 32)] ++
    (List.replicate 6 [Field.riceI16 32, .riceI8 (inputRows * 32)]).flatten ++
    (List.replicate 60 [Field.rawI32 16, .riceI8 (16 * 64), .rawI32 32, .riceI8 (32 * 32),
      .rawI32 1, .riceI16 160]).flatten

/-- `NetworkSmall::from_bytes`: three phase tables, then thirty output heads. -/
def smallFields : List Field :=
  (List.replicate 3 [Field.riceI16 16, .riceI8 (inputRows * 16)]).flatten ++
    (List.replicate 30 [Field.rawI32 1, .riceI16 16]).flatten

def HeaderContract : Prop :=
  ∀ data : List Nat,
    (openReader data = .ok 8 ↔
      8 ≤ data.length ∧ data.take 4 = magic ∧ littleEndian ((data.drop 4).take 4) = versionCrc) ∧
    (data.length < 8 → openReader data = .error .eof) ∧
    ∀ offset, openReader data = .ok offset → offset = 8

theorem headerContract_proven : HeaderContract := by
  intro data
  unfold openReader
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · intro h
      split at h
      · cases h
      · split at h
        · cases h
        · split at h
          · cases h
          · rename_i a b c
            exact ⟨by omega, Decidable.not_not.mp b, Decidable.not_not.mp c⟩
    · rintro ⟨len, head, crc⟩
      simp [show ¬ data.length < 8 by omega, head, crc]
  · intro short
    simp [short]
  · intro offset h
    split at h
    · cases h
    · split at h
      · cases h
      · split at h
        · cases h
        · cases h
          rfl

def SectionContract : Prop :=
  ∀ (data : List Nat) (offset : Nat) (payload : List Nat) (next : Nat),
    readSection data offset = .ok (payload, next) →
      next = offset + 4 + payload.length ∧ next ≤ data.length ∧
      payload.length = littleEndian ((data.drop offset).take 4) ∧
      ∀ i, i < payload.length → payload[i]? = data[offset + 4 + i]?

theorem sectionContract_proven : SectionContract := by
  intro data offset payload next h
  unfold readSection at h
  split at h
  · cases h
  · dsimp only at h
    split at h
    · cases h
    · rename_i header body
      injection h with h
      injection h with hp hn
      have len : payload.length = littleEndian ((data.drop offset).take 4) := by
        rw [← hp, List.length_take, List.length_drop]
        omega
      refine ⟨by omega, by omega, len, ?_⟩
      intro i hi
      rw [← hp, List.getElem?_take, List.getElem?_drop]
      rw [← len]
      simp [hi]

def ZigZagContract : Prop :=
  (∀ x : Int, unzigzag (zigzag x) = x) ∧
  (∀ z : Nat, zigzag (unzigzag z) = z) ∧
  (∀ bits z : Nat, 0 < bits → z < 2 ^ bits →
    -(2 ^ (bits - 1) : Int) ≤ unzigzag z ∧ unzigzag z < 2 ^ (bits - 1)) ∧
  (∀ bits : Nat, ∀ x : Int, 0 < bits → -(2 ^ (bits - 1) : Int) ≤ x → x < 2 ^ (bits - 1) →
    zigzag x < 2 ^ bits)

private theorem pow_split (bits : Nat) (pos : 0 < bits) : 2 ^ bits = 2 * 2 ^ (bits - 1) := by
  obtain ⟨n, rfl⟩ : ∃ n, bits = n + 1 := ⟨bits - 1, by omega⟩
  rw [Nat.add_sub_cancel, Nat.pow_succ, Nat.mul_comm]

private theorem unzigzag_range (bits z : Nat) (pos : 0 < bits) (small : z < 2 ^ bits) :
    -(2 ^ (bits - 1) : Int) ≤ unzigzag z ∧ unzigzag z < 2 ^ (bits - 1) := by
  have split := pow_split bits pos
  have cast : ((2 ^ (bits - 1) : Nat) : Int) = (2 : Int) ^ (bits - 1) := by
    simp only [Int.natCast_pow, Int.cast_ofNat_Int]
  rw [← cast]
  unfold unzigzag
  split <;> omega

theorem zigZagContract_proven : ZigZagContract := by
  refine ⟨?_, ?_, unzigzag_range, ?_⟩
  · intro x
    unfold unzigzag zigzag
    split <;> split <;> omega
  · intro z
    unfold unzigzag zigzag
    split <;> split <;> omega
  · intro bits x pos lo hi
    have split := pow_split bits pos
    have cast : ((2 ^ (bits - 1) : Nat) : Int) = (2 : Int) ^ (bits - 1) := by
      simp only [Int.natCast_pow, Int.cast_ofNat_Int]
    rw [← cast] at lo hi
    unfold zigzag
    split <;> omega

/-- The Rust expression `((z >> 1) ^ 0u32.wrapping_sub(z & 1)) as i8` on a byte-sized code. -/
def unzigzagWord (z : BitVec 32) : BitVec 32 := (z >>> 1) ^^^ (0 - (z &&& 1))

def UnzigzagWordContract : Prop :=
  (∀ z : Nat, z < 256 → ((unzigzagWord (BitVec.ofNat 32 z)).truncate 8).toInt = unzigzag z) ∧
  (∀ z : Nat, z < 65536 → ((unzigzagWord (BitVec.ofNat 32 z)).truncate 16).toInt = unzigzag z)

private theorem unzigzagWord_byte : ∀ z : Fin 256,
    ((unzigzagWord (BitVec.ofNat 32 z.val)).truncate 8).toInt = unzigzag z.val := by
  decide +kernel

private theorem unzigzagWord_word (z : Nat) (small : z < 65536) :
    ((unzigzagWord (BitVec.ofNat 32 z)).truncate 16).toInt = unzigzag z := by
  have one : (1 : BitVec 32).toNat = 1 := rfl
  have low : BitVec.ofNat 32 z &&& 1 = BitVec.ofNat 32 (z % 2) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_and, BitVec.toNat_ofNat, BitVec.toNat_ofNat, one, Nat.and_one_is_mod]
    omega
  have shifted : (BitVec.ofNat 32 z >>> 1).toNat = z / 2 := by
    simp only [BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, Nat.shiftRight_eq_div_pow]
    omega
  have even (x : BitVec 32) : x ^^^ (0 - BitVec.ofNat 32 0) = x := by
    have zero : (0 : BitVec 32) - BitVec.ofNat 32 0 = 0#32 := by decide
    rw [zero, BitVec.xor_zero]
  have odd (x : BitVec 32) : x ^^^ (0 - BitVec.ofNat 32 1) = ~~~x := by
    have ones : (0 : BitVec 32) - BitVec.ofNat 32 1 = BitVec.allOnes 32 := by decide
    rw [ones, BitVec.xor_allOnes]
  unfold unzigzagWord unzigzag
  rw [low, BitVec.toInt_eq_toNat_cond]
  rcases Nat.mod_two_eq_zero_or_one z with h | h
  · rw [h, even]
    simp only [BitVec.truncate, BitVec.toNat_setWidth, shifted, ↓reduceIte]
    split <;> omega
  · rw [h, odd]
    simp only [BitVec.truncate, BitVec.toNat_setWidth, BitVec.toNat_not, shifted]
    split <;> omega

theorem unzigzagWordContract_proven : UnzigzagWordContract :=
  ⟨fun z small => unzigzagWord_byte ⟨z, small⟩, unzigzagWord_word⟩

private theorem rice_bound (a p q r : Nat) (hp : 0 < p) (ha : 0 < a) (hq : q ≤ (a * p - 1) / p)
    (hr : r < p) : q * p + r < a * p := by
  have lt : (a * p - 1) / p < a := (Nat.div_lt_iff_lt_mul hp).mpr (by
    have : 0 < a * p := Nat.mul_pos ha hp
    omega)
  have step : (q + 1) * p ≤ a * p := Nat.mul_le_mul_right p (by omega)
  rw [Nat.add_mul, Nat.one_mul] at step
  omega

/-- A quotient that passes the overflow check keeps the reassembled code inside the value width, so
    the shift-or equals the sum and the narrowing cast loses nothing. -/
def RiceValueContract : Prop :=
  ∀ (codec : Codec) (k q r : Nat), k ≤ codec.valueBits → q ≤ maxQuotient codec k → r < 2 ^ k →
    q * 2 ^ k + r < 2 ^ codec.valueBits ∧ q <<< k ||| r = q * 2 ^ k + r ∧
    ∀ z, z < 2 ^ codec.valueBits →
      z / 2 ^ k ≤ maxQuotient codec k ∧ z / 2 ^ k * 2 ^ k + z % 2 ^ k = z

theorem riceValueContract_proven : RiceValueContract := by
  intro codec k q r hk hq hr
  have pow : 2 ^ codec.valueBits = 2 ^ (codec.valueBits - k) * 2 ^ k := by
    rw [← Nat.pow_add]
    congr 1
    omega
  refine ⟨?_, ?_, ?_⟩
  · rw [pow]
    apply rice_bound _ _ _ _ (Nat.two_pow_pos _) (Nat.two_pow_pos _) _ hr
    rw [← pow]
    exact hq
  · rw [← Nat.shiftLeft_add_eq_or_of_lt hr, Nat.shiftLeft_eq]
  · intro z hz
    refine ⟨?_, by rw [Nat.mul_comm]; exact Nat.div_add_mod z (2 ^ k)⟩
    unfold maxQuotient
    exact Nat.div_le_div_right (by omega)

private theorem window_lt (data : List Nat) : ∀ n c, window data c n < 2 ^ n := by
  intro n
  induction n with
  | zero => intro c; simp [window]
  | succ n ih =>
    intro c
    have rest := ih (c + 1)
    have b : bit data c < 2 := Nat.mod_lt _ (by decide)
    rw [window, Nat.pow_succ]
    omega

private theorem readBits_spec {data : List Nat} {c n v c' : Nat}
    (h : readBits data c n = .ok (v, c')) : c' = c + n ∧ v < 2 ^ n := by
  unfold readBits at h
  split at h
  · rename_i zero
    injection h with h
    injection h with hv hc
    subst zero
    exact ⟨by omega, by omega⟩
  · split at h
    · cases h
    · injection h with h
      injection h with hv hc
      exact ⟨hc.symm, hv ▸ window_lt data n c⟩

private theorem scanUnary_spec {data : List Nat} :
    ∀ (fuel i q v c' : Nat), scanUnary data fuel i q = .ok (v, c') →
      q ≤ v ∧ c' = i + (v - q) + 1 ∧ bit data (i + (v - q)) = 1 ∧
        ∀ j, j < v - q → bit data (i + j) = 0 := by
  intro fuel
  induction fuel with
  | zero => intro i q v c' h; cases h
  | succ fuel ih =>
    intro i q v c' h
    unfold scanUnary at h
    split at h
    · rename_i one
      injection h with h
      injection h with hv hc
      subst hv
      refine ⟨Nat.le_refl _, by omega, by simpa using one, ?_⟩
      intro j hj
      omega
    · rename_i zero
      obtain ⟨le, pos, hit, run⟩ := ih (i + 1) (q + 1) v c' h
      refine ⟨by omega, by omega, ?_, ?_⟩
      · have : i + (v - q) = i + 1 + (v - (q + 1)) := by omega
        rw [this]
        exact hit
      · intro j hj
        by_cases first : j = 0
        · subst first
          have two : bit data i < 2 := Nat.mod_lt _ (by decide)
          simp only [Nat.add_zero]
          omega
        · have := run (j - 1) (by omega)
          have shift : i + 1 + (j - 1) = i + j := by omega
          rw [shift] at this
          exact this

def BitCursorContract : Prop :=
  ∀ (data : List Nat) (c : Nat),
    (∀ n v c', readBits data c n = .ok (v, c') → c' = c + n ∧ v < 2 ^ n) ∧
    (∀ q c', readUnary data c = .ok (q, c') →
      c' = c + q + 1 ∧ bit data (c + q) = 1 ∧ ∀ j, j < q → bit data (c + j) = 0)

theorem bitCursorContract_proven : BitCursorContract := by
  intro data c
  refine ⟨fun n v c' h => readBits_spec h, ?_⟩
  intro q c' h
  obtain ⟨_, pos, hit, run⟩ := scanUnary_spec _ c 0 q c' h
  exact ⟨by omega, by simpa using hit, by simpa using run⟩

def InRange (bits : Nat) (v : Int) : Prop := -(2 ^ (bits - 1) : Int) ≤ v ∧ v < 2 ^ (bits - 1)

private theorem signed_range (bits v : Nat) (pos : 0 < bits) (small : v < 2 ^ bits) :
    InRange bits (signed bits v) := by
  have split := pow_split bits pos
  have cast : ((2 ^ (bits - 1) : Nat) : Int) = (2 : Int) ^ (bits - 1) := by
    simp only [Int.natCast_pow, Int.cast_ofNat_Int]
  have wide : ((2 ^ bits : Nat) : Int) = (2 : Int) ^ bits := by
    simp only [Int.natCast_pow, Int.cast_ofNat_Int]
  unfold InRange signed
  rw [← cast, ← wide]
  split <;> omega

private theorem readRaw_spec (codec : Codec) (data : List Nat) (pos : 0 < codec.valueBits) :
    ∀ (n c : Nat) (values : List Int) (c' : Nat), readRaw codec data n c = .ok (values, c') →
      values.length = n ∧ ∀ v ∈ values, InRange codec.valueBits v := by
  intro n
  induction n with
  | zero =>
    intro c values c' h
    injection h with h
    injection h with hv
    subst hv
    exact ⟨rfl, by simp⟩
  | succ n ih =>
    intro c values c' h
    unfold readRaw at h
    split at h
    · cases h
    · rename_i v c1 hb
      split at h
      · cases h
      · rename_i rest c2 hr
        injection h with h
        injection h with hv
        subst hv
        obtain ⟨len, range⟩ := ih c1 rest c2 hr
        refine ⟨by simp [len], ?_⟩
        intro x mem
        rcases List.mem_cons.mp mem with rfl | tail
        · exact signed_range _ _ pos (readBits_spec hb).2
        · exact range x tail

private theorem readRice_spec (codec : Codec) (data : List Nat) (k : Nat)
    (pos : 0 < codec.valueBits) (hk : k ≤ codec.valueBits) :
    ∀ (n c : Nat) (values : List Int) (c' : Nat), readRice codec data k n c = .ok (values, c') →
      values.length = n ∧ ∀ v ∈ values, InRange codec.valueBits v := by
  intro n
  induction n with
  | zero =>
    intro c values c' h
    injection h with h
    injection h with hv
    subst hv
    exact ⟨rfl, by simp⟩
  | succ n ih =>
    intro c values c' h
    unfold readRice at h
    split at h
    · cases h
    · rename_i q c1 hu
      split at h
      · cases h
      · rename_i r c2 hb
        split at h
        · cases h
        · rename_i fits
          split at h
          · cases h
          · rename_i rest c3 hr
            injection h with h
            injection h with hv
            subst hv
            obtain ⟨len, range⟩ := ih c2 rest c3 hr
            refine ⟨by simp [len], ?_⟩
            intro x mem
            rcases List.mem_cons.mp mem with rfl | tail
            · exact unzigzag_range _ _ pos
                (riceValueContract_proven codec k q r hk (by omega) (readBits_spec hb).2).1
            · exact range x tail

private theorem zero_range (bits : Nat) : InRange bits 0 := by
  have : (0 : Int) < 2 ^ (bits - 1) := Int.pow_pos (by decide)
  unfold InRange
  omega

private theorem readBlock_spec (codec : Codec) (data : List Nat)
    (known : codec = i8Codec ∨ codec = i16Codec) (size c : Nat) (values : List Int) (c' : Nat)
    (h : readBlock codec data size c = .ok (values, c')) :
    values.length = size ∧ ∀ v ∈ values, InRange codec.valueBits v := by
  have pos : 0 < codec.valueBits := by rcases known with rfl | rfl <;> decide
  unfold readBlock at h
  split at h
  · cases h
  · rename_i mode c1 hb
    split at h
    · injection h with h
      injection h with hv
      subst hv
      refine ⟨List.length_replicate, ?_⟩
      intro v mem
      rw [(List.mem_replicate.mp mem).2]
      exact zero_range _
    · split at h
      · exact readRaw_spec codec data pos size c1 values c' h
      · rename_i nonzero notRaw
        have small := (readBits_spec hb).2
        have hk : mode - 1 ≤ codec.valueBits := by
          rcases known with rfl | rfl
          · have : mode < 8 := small
            show mode - 1 ≤ 8
            omega
          · have : mode < 16 := small
            show mode - 1 ≤ 16
            omega
        exact readRice_spec codec data (mode - 1) pos hk size c1 values c' h

private theorem decodeBlocks_spec (codec : Codec) (data : List Nat)
    (known : codec = i8Codec ∨ codec = i16Codec) :
    ∀ (fuel remaining c : Nat) (values : List Int) (c' : Nat), remaining ≤ fuel →
      decodeBlocks codec data fuel remaining c = .ok (values, c') →
      values.length = remaining ∧ ∀ v ∈ values, InRange codec.valueBits v := by
  intro fuel
  induction fuel with
  | zero =>
    intro remaining c values c' le h
    injection h with h
    injection h with hv
    subst hv
    exact ⟨by simp; omega, by simp⟩
  | succ fuel ih =>
    intro remaining c values c' le h
    unfold decodeBlocks at h
    split at h
    · rename_i done
      injection h with h
      injection h with hv
      subst hv
      exact ⟨by simp [done], by simp⟩
    · rename_i more
      split at h
      · cases h
      · rename_i block c1 hb
        split at h
        · cases h
        · rename_i rest c2 hr
          injection h with h
          injection h with hv
          subst hv
          obtain ⟨blockLen, blockRange⟩ := readBlock_spec codec data known _ c block c1 hb
          obtain ⟨restLen, restRange⟩ := ih _ c1 rest c2 (by omega) hr
          refine ⟨by rw [List.length_append, blockLen, restLen]; omega, ?_⟩
          intro v mem
          rcases List.mem_append.mp mem with left | right
          · exact blockRange v left
          · exact restRange v right

/-- An accepted tensor has exactly the requested element count, every element fits its integer
    type, and at most seven zero padding bits follow the last value. -/
def DecodeContract : Prop :=
  ∀ (codec : Codec) (payload : List Nat) (count : Nat) (values : List Int),
    codec = i8Codec ∨ codec = i16Codec → decode codec payload count = .ok values →
      values.length = count ∧ (∀ v ∈ values, InRange codec.valueBits v) ∧
      ∃ c, decodeBlocks codec payload count count 0 = .ok (values, c) ∧
        8 * payload.length - c < 8 ∧ window payload c (8 * payload.length - c) = 0

theorem decodeContract_proven : DecodeContract := by
  intro codec payload count values known h
  unfold decode at h
  split at h
  · cases h
  · rename_i decoded c hd
    split at h
    · cases h
    · rename_i clean
      injection h with hv
      subst hv
      obtain ⟨len, range⟩ := decodeBlocks_spec codec payload known count count 0 decoded c
        (Nat.le_refl _) hd
      refine ⟨len, range, c, hd, ?_⟩
      unfold checkEof at clean
      dsimp only at clean
      split at clean
      · cases clean
      · rename_i ok
        constructor
        · omega
        · exact Decidable.not_not.mp (fun ne => ok (.inr ne))

private theorem littleWords_length : ∀ (n : Nat) (payload : List Nat), payload.length = 4 * n →
    (littleWords payload).length = n := by
  intro n
  induction n with
  | zero =>
    intro payload len
    have : payload = [] := List.length_eq_zero_iff.mp (by omega)
    subst this
    rfl
  | succ n ih =>
    intro payload len
    match payload, len with
    | a :: b :: c :: d :: rest, len =>
      simp only [littleWords, List.length_cons]
      rw [ih rest (by simp only [List.length_cons] at len; omega)]

private theorem readFields_spec (data : List Nat) :
    ∀ (fields : List Field) (offset : Nat) (values : List (List Int)) (next : Nat),
      readFields data fields offset = .ok (values, next) →
      offset ≤ next ∧ values.length = fields.length ∧
      ∀ i (hi : i < fields.length) (hv : i < values.length),
        values[i].length = fields[i].count := by
  intro fields
  induction fields with
  | nil =>
    intro offset values next h
    injection h with h
    injection h with hv hn
    subst hv hn
    exact ⟨Nat.le_refl _, rfl, fun i hi => absurd hi (by simp)⟩
  | cons field rest ih =>
    intro offset values next h
    unfold readFields at h
    split at h
    · cases h
    · rename_i head mid hf
      split at h
      · cases h
      · rename_i tail last hr
        injection h with h
        injection h with hv hn
        subst hv hn
        obtain ⟨le, len, each⟩ := ih mid tail last hr
        unfold readField at hf
        split at hf
        · cases hf
        · rename_i payload after hs
          split at hf
          · cases hf
          · rename_i decoded hd
            injection hf with hf
            injection hf with hhead hmid
            subst hhead hmid
            obtain ⟨advance, inside, _, _⟩ := sectionContract_proven data offset payload after hs
            have headLen : decoded.length = field.count := by
              cases field with
              | riceI8 n => exact (decodeContract_proven i8Codec payload n decoded (.inl rfl) hd).1
              | riceI16 n => exact (decodeContract_proven i16Codec payload n decoded (.inr rfl) hd).1
              | rawI32 n =>
                change (if payload.length ≠ 4 * n then Except.error ReadError.invalid
                  else Except.ok (littleWords payload)) = Except.ok decoded at hd
                split at hd
                · cases hd
                · rename_i exact
                  injection hd with hd
                  subst hd
                  exact littleWords_length n payload (Decidable.not_not.mp exact)
            refine ⟨by omega, by simp [len], ?_⟩
            intro i hi hv
            cases i with
            | zero => exact headLen
            | succ i => exact each i (by simpa using hi) (by simpa using hv)

/-- A loaded container has a valid header, one tensor of the declared length per field in order,
    and no byte beyond the last section. -/
def LoadContract : Prop :=
  ∀ (fields : List Field) (data : List Nat) (values : List (List Int)),
    load fields data = .ok values →
      openReader data = .ok 8 ∧ readFields data fields 8 = .ok (values, data.length) ∧
      values.length = fields.length ∧
      ∀ i (hi : i < fields.length) (hv : i < values.length), values[i].length = fields[i].count

theorem loadContract_proven : LoadContract := by
  intro fields data values h
  unfold load at h
  split at h
  · cases h
  · rename_i offset ho
    have eight := (headerContract_proven data).2.2 offset ho
    subst eight
    split at h
    · cases h
    · rename_i decoded last hr
      split at h
      · cases h
      · rename_i whole
        injection h with hv
        subst hv
        have atEnd : last = data.length := Decidable.not_not.mp whole
        subst atEnd
        obtain ⟨_, len, each⟩ := readFields_spec data fields 8 decoded _ hr
        exact ⟨ho, hr, len, each⟩

def LayoutContract : Prop :=
  mainFields.length = 374 ∧ smallFields.length = 66 ∧
  (mainFields.map Field.count).sum = 207848156 ∧ (smallFields.map Field.count).sum = 44510382

theorem layoutContract_proven : LayoutContract := by
  unfold LayoutContract
  decide +kernel

end NeuralReversi.Eval.Nrw1
