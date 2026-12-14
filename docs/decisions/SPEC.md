# `docs/decisions/SPEC.md` — 결정 원장 정본 스키마 및 검증기 계약

이 문서는 본 프로젝트의 설계 결정 원장(`docs/decisions/`)을 구성하는 5종 레지스터 JSON 파일의 구조, 식별자 문법, 정합성 규칙, 그리고 `cargo xtask` 자동 검증기 계약을 정본으로 규정합니다.

---

## 1. 레지스터 5종 및 최상위 스키마

결정 원장은 `docs/decisions/` 디렉토리 아래에 다음 5개 JSON 파일로 구성합니다.

| 파일 경로 | 레지스터 이름 | 용도 | 식별자 정규식 |
|---|---|---|---|
| `docs/decisions/invariants.json` | `invariants` | 프로젝트 불변식 | `^F-[1-9][0-9]*$` |
| `docs/decisions/decisions.json` | `decisions` | 확정된 설계 결정 | `^DQ-[1-9][0-9]*$` |
| `docs/decisions/deferred.json` | `deferred` | 조건부 이연 항목 | `^O-[1-9][0-9]*$` |
| `docs/decisions/rejected.json` | `rejected` | 기각된 설계안 | `^rej:[a-z0-9]+(-[a-z0-9]+)*$` |
| `docs/decisions/glossary.json` | `glossary` | 프로젝트 도메인 어휘 정의 | `^term:[a-z0-9]+(-[a-z0-9]+)*$` |

5종 레지스터 파일은 모두 다음과 같은 최상위 JSON 객체 구조를 따릅니다.

```json
{
  "schema_version": 1,
  "entries": []
}
```

- `schema_version`: 양의 정수이며 현재 정본 버전은 `1`입니다.
- `entries`: 해당 레지스터의 항목 객체를 담는 JSON 배열입니다.

---

## 2. 레지스터별 필수 필드 명세

모든 레지스터의 각 항목 객체는 아래에 명시된 필수 필드를 빠짐없이 포함해야 합니다.

### 2.1 `invariants.json` (`^F-[1-9][0-9]*$`)

| 필드 | 타입 | 설명 |
|---|---|---|
| `id` | `string` | `^F-[1-9][0-9]*$` 형식의 고유 식별자입니다. |
| `title` | `string` | 불변식의 간결한 제목입니다. |
| `statement` | `string` | 불변식이 강제하는 규범 문면입니다. |
| `rationale` | `string` | 이 불변식을 도입한 설계 근거입니다. |
| `introduced_in` | `string` | 도입 페이즈의 절대 표기(`^[a-z]+-[1-9][0-9]*$`)입니다. |
| `enforcement` | `string` | 이 불변식을 검증하거나 집행하는 수단입니다. |

### 2.2 `decisions.json` (`^DQ-[1-9][0-9]*$`)

| 필드 | 타입 | 설명 |
|---|---|---|
| `id` | `string` | `^DQ-[1-9][0-9]*$` 형식의 고유 식별자입니다. |
| `title` | `string` | 설계 결정의 간결한 제목입니다. |
| `status` | `string` | `"active"` 또는 `"superseded"` 가운데 하나입니다. |
| `phase` | `string` | 결정을 확정한 페이즈의 절대 표기(`^[a-z]+-[1-9][0-9]*$`)입니다. |
| `decision` | `string` | 확정된 설계 결정의 구체적인 내용입니다. |
| `rationale` | `string` | 이 설계 결정을 채택한 근거입니다. |
| `affects` | `string[]` | 이 결정이 영향을 미치는 경로 또는 모듈 목록입니다. |
| `supersedes` | `string[]` | 이 결정이 대체하는 기존 결정 ID 목록입니다. |

### 2.3 `deferred.json` (`^O-[1-9][0-9]*$`)

| 필드 | 타입 | 설명 |
|---|---|---|
| `id` | `string` | `^O-[1-9][0-9]*$` 형식의 고유 식별자입니다. |
| `title` | `string` | 이연 항목의 간결한 제목입니다. |
| `status` | `string` | `"살아 있음"`, `"발화"`, `"닫힘"` 가운데 하나입니다. |
| `close_reason` | `string \| null` | `null` 또는 `"소비"`, `"해소"`, `"철회"`, `"기각"` 가운데 하나입니다. |
| `introduced_in` | `string` | 도입 페이즈의 절대 표기(`^[a-z]+-[1-9][0-9]*$`)입니다. |
| `reopen_condition` | `string` | 이연 항목을 다시 열어 논의할 조건입니다. |
| `description` | `string` | 이연 항목의 맥락과 범위를 서술하는 설명입니다. |
| `resolution_note` | `string` | 처분 결과나 경과를 기록하는 비고입니다. |

### 2.4 `rejected.json` (`^rej:[a-z0-9]+(-[a-z0-9]+)*$`)

| 필드 | 타입 | 설명 |
|---|---|---|
| `id` | `string` | `^rej:[a-z0-9]+(-[a-z0-9]+)*$` 형식의 고유 식별자입니다. |
| `title` | `string` | 기각된 설계안의 간결한 제목입니다. |
| `introduced_in` | `string` | 기각이 확정된 페이즈의 절대 표기(`^[a-z]+-[1-9][0-9]*$`)입니다. |
| `proposal` | `string` | 검토 대상이었던 설계안의 내용입니다. |
| `rationale` | `string` | 이 설계안을 기각한 근거입니다. |
| `alternative` | `string` | 기각된 안 대신 채택한 대안입니다. |

### 2.5 `glossary.json` (`^term:[a-z0-9]+(-[a-z0-9]+)*$`)

| 필드 | 타입 | 설명 |
|---|---|---|
| `id` | `string` | `^term:[a-z0-9]+(-[a-z0-9]+)*$` 형식의 고유 식별자입니다. |
| `term` | `string` | 정의 대상인 도메인 용어입니다. |
| `introduced_in` | `string` | 용어를 도입한 페이즈의 절대 표기(`^[a-z]+-[1-9][0-9]*$`)입니다. |
| `definition` | `string` | 프로젝트에서 사용하는 용어의 정본 정의입니다. |
| `notes` | `string` | 용례나 구분 기준을 보충하는 참고 사항입니다. |

---

## 3. 정합성 규칙

결정 원장 전체는 다음 네 가지 정합성 규칙을 항상 만족해야 합니다.

1. **전역 ID 유일성**: 5종 레지스터 전체에서 동일한 `id` 값이 두 번 이상 나타나지 않아야 합니다.
2. **식별자 문법 일치**: 각 항목의 `id` 필드는 자신이 속한 레지스터의 식별자 정규식과 완전히 일치해야 합니다.
3. **이연 항목 상태와 닫힘 사유 정합성**: `deferred.json`의 각 항목에서 `status`가 `"닫힘"`이면 `close_reason`은 반드시 `null`이 아닌 허용 값(`"소비"`, `"해소"`, `"철회"`, `"기각"`)이어야 하며, `status`가 `"닫힘"`이 아니면(`"살아 있음"` 또는 `"발화"`) `close_reason`은 반드시 `null`이어야 합니다.
4. **절대 페이즈 표기 강제**: `introduced_in` 필드와 `phase` 필드는 모두 `^[a-z]+-[1-9][0-9]*$` 형식의 절대 페이즈 표기만 허용합니다.

---

## 4. 검증기 계약 (`cargo xtask`)

### 4.1 `cargo xtask check-ledger` 6종 검증 항목

`cargo xtask check-ledger`는 아래 6종 항목을 모두 검증하고, 하나라도 위반이 발생하면 0이 아닌 종료 코드로 실패하며, 모두 통과하면 원장 5종 항목 수와 합계, `DD:` 표지 총수, 공개 문서 내부 표지 누출 건수, 금지 패턴 건수, `unsafe` 건수 요약을 출력합니다.

1. **원장 스키마 및 정합성 검증**: `docs/decisions/` 아래 5종 JSON 파일을 역직렬화하여 `schema_version == 1`, 레지스터별 필수 필드, 식별자 정규식, 전역 ID 유일성, `deferred.json`의 `status`와 `close_reason` 정합성, `introduced_in` 및 `phase`의 절대 페이즈 표기(`^[a-z]+-[1-9][0-9]*$`)를 검증합니다.
2. **`// DD:<ID>` 표지 실존성, 에러 문면 격리 및 공개 문서 내부 표지 격리 검증**: 워크스페이스 전체 Rust 파일(`src/`, `crates/*/src/`, `tests/`, `crates/*/tests/`, `xtask/src/`)에서 `// DD:<ID>` 표지를 추출하여 모든 ID가 원장 5종에 실존하는지 확인하고, `Display` 구현과 에러 문자열 리터럴 내부에 `DD:` 문자열이 섞이지 않았는지 검증합니다. 아울러 모든 배포 대상 크레이트(`src/`, `crates/*/src/`, `#[cfg(test)]` 제외)의 공개 문서 주석(`//!`, `///`)과 실존하는 공개 마크다운 파일(`README.md`, `crates/*/README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `docs/guides/**/*.md`, `docs/reference/**/*.md`)에서 내부 원장 표지(`(?:^|[^A-Za-z0-9_-])DD:`, `\bDQ-[1-9][0-9]*\b`, `\bO-[1-9][0-9]*\b`)가 0건인지 검증합니다.
3. **프로덕션 금지 패턴 0건 검증**: 프로덕션 코드(`src/`, `crates/*/src/` 가운데 `#[cfg(test)]` 모듈 바깥 영역)에서 문자열 리터럴과 주석을 제외한 코드 토큰 기준으로 `.unwrap()`, 직전 비공백 줄에 `// INVARIANT:` 주석이 없는 `.expect(`, `panic!(`, `todo!(`, `unimplemented!(`, `unsafe` 키워드가 모두 0건인지 검증합니다.
4. **크레이트 루트 `#![deny(unsafe_code)]` 및 와일드카드 재노출 0건 검증**: 모든 크레이트 루트(`src/lib.rs`, `crates/*/src/lib.rs`, `crates/*/src/main.rs`, `xtask/src/main.rs`)에 `#![deny(unsafe_code)]` 선언이 존재하는지 확인하고, 최상위 파사드 `src/lib.rs`에 와일드카드 재노출(`pub use ...::*;`)이 0건인지 검증합니다.
5. **미구현 이연 ID 실존성 검증**: 프로덕션 코드 내부의 `Unimplemented { deferred_id: "..."` 인용 ID가 모두 `docs/decisions/deferred.json`에 존재하는지 검증합니다.
6. **미병합 엔트리 카드 잔존 검사 및 요약 출력**: 리포지토리 루트에 미병합 `ENTRY_CARD_*.json` 파일이 남아 있지 않은지 검사하고, 원장 5종 항목 수와 합계, `DD:` 표지 총수, 공개 문서 내부 표지 누출 건수, 금지 패턴 건수, `unsafe` 건수, 와일드카드 재노출 건수를 요약 출력합니다.

### 4.2 `cargo xtask ci` 6단계 실행 순서

`cargo xtask ci`는 다음 6단계를 순서대로 실행하며, 어느 한 단계라도 실패하면 즉시 중단합니다. `[2/6]`~`[5/6]`에서는 기본 무의존성(`-p nltk-resf-infra -p nltk-resf`, `http` 피처 비활성) 빌드와 전체 워크스페이스(`--workspace`, `nltk-resf-cli` 및 `http` 피처 활성) 빌드를 양방향으로 검증합니다.

1. `cargo fmt --all -- --check`
2. `cargo clippy -p nltk-resf-infra -p nltk-resf --all-targets -- -D warnings` 이어서 `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo test -p nltk-resf-infra -p nltk-resf` 이어서 `cargo test --workspace`
4. `cargo test --doc -p nltk-resf-infra -p nltk-resf` 이어서 `cargo test --doc --workspace`
5. `RUSTDOCFLAGS="-D warnings" cargo doc -p nltk-resf-infra -p nltk-resf --no-deps` 이어서 `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
6. `cargo xtask check-ledger` (내부 검증 함수 직접 호출) 이어서 기본 무의존성 `cargo tree` 격리 검사(`cargo tree -p nltk-resf-infra -e normal` 및 `cargo tree -p nltk-resf -e normal` 출력에서 `ureq`·`rustls` 0건 확인)

---

## 5. 원장 병합 및 편집 절차

원장 레지스터에 신규 항목을 추가하거나 기존 항목을 수정할 때는 `.agents/rules/decision-ledger.md`의 병합 절차와 구조화 문서 국소 편집 규율을 따릅니다.
