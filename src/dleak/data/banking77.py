from __future__ import annotations

import random
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from dleak.config import Config, Data, load_config
from dleak.io import Record, write_pool

POOLS = ("private", "shadow", "dev", "test")

# The 77 intents grouped into 8 topic labels; each intent appears exactly once.
GROUPS: dict[str, tuple[str, ...]] = {
    "card_ordering_setup": (
        "activate_my_card",
        "card_about_to_expire",
        "card_arrival",
        "card_delivery_estimate",
        "card_linking",
        "get_physical_card",
        "getting_spare_card",
        "getting_virtual_card",
        "get_disposable_virtual_card",
        "order_physical_card",
        "disposable_card_limits",
        "visa_or_mastercard",
        "supported_cards_and_currencies",
        "apple_pay_or_google_pay",
    ),
    "card_problems_security": (
        "card_not_working",
        "card_swallowed",
        "compromised_card",
        "contactless_not_working",
        "lost_or_stolen_card",
        "lost_or_stolen_phone",
        "pin_blocked",
        "change_pin",
        "passcode_forgotten",
        "virtual_card_not_working",
        "card_acceptance",
    ),
    "card_payments_refunds": (
        "card_payment_fee_charged",
        "card_payment_not_recognised",
        "card_payment_wrong_exchange_rate",
        "declined_card_payment",
        "pending_card_payment",
        "reverted_card_payment?",
        "transaction_charged_twice",
        "direct_debit_payment_not_recognised",
        "extra_charge_on_statement",
        "Refund_not_showing_up",
        "request_refund",
    ),
    "cash_atm": (
        "atm_support",
        "cash_withdrawal_charge",
        "cash_withdrawal_not_recognised",
        "declined_cash_withdrawal",
        "pending_cash_withdrawal",
        "wrong_amount_of_cash_received",
        "wrong_exchange_rate_for_cash_withdrawal",
    ),
    "top_up": (
        "automatic_top_up",
        "pending_top_up",
        "top_up_by_bank_transfer_charge",
        "top_up_by_card_charge",
        "top_up_by_cash_or_cheque",
        "top_up_failed",
        "top_up_limits",
        "top_up_reverted",
        "topping_up_by_card",
        "verify_top_up",
        "balance_not_updated_after_cheque_or_cash_deposit",
    ),
    "transfers": (
        "balance_not_updated_after_bank_transfer",
        "beneficiary_not_allowed",
        "cancel_transfer",
        "declined_transfer",
        "failed_transfer",
        "pending_transfer",
        "receiving_money",
        "transfer_fee_charged",
        "transfer_into_account",
        "transfer_not_received_by_recipient",
        "transfer_timing",
    ),
    "exchange_currency": (
        "exchange_charge",
        "exchange_rate",
        "exchange_via_app",
        "fiat_currency_support",
        "country_support",
    ),
    "account_identity": (
        "age_limit",
        "edit_personal_details",
        "terminate_account",
        "unable_to_verify_identity",
        "verify_my_identity",
        "verify_source_of_funds",
        "why_verify_identity",
    ),
}
LABEL_OF_INTENT = {intent: label for label, intents in GROUPS.items() for intent in intents}


# Used by build_pools; both Banking77 splits are merged, since our pools replace them.
def load_banking77(data: Data) -> list[Record]:
    from datasets import load_dataset

    ds = load_dataset(data.dataset, revision=data.revision)
    records = []
    for split in ("train", "test"):
        names = ds[split].features["label"].names
        for i, row in enumerate(ds[split]):
            intent = names[row["label"]]
            records.append(Record(f"{split}-{i:05d}", row["text"], LABEL_OF_INTENT[intent], intent))
    return records


# Used by build_pools. Near-duplicates would let a non-member look like a member that was copied,
# so each cluster of near-duplicates (within a label) is reduced to its first record.
def collapse_near_duplicates(records: Sequence[Record], threshold: float) -> list[Record]:
    grams = [_word_trigrams(r.text) for r in records]
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Only records sharing a trigram can reach the threshold, so compare against those alone.
    seen: dict[tuple[str, tuple[str, ...]], list[int]] = defaultdict(list)
    for i, (r, g) in enumerate(zip(records, grams, strict=True)):
        for j in {j for gram in g for j in seen[r.label, gram]}:
            if len(g & grams[j]) / len(g | grams[j]) >= threshold:
                a, b = find(i), find(j)
                parent[max(a, b)] = min(a, b)
        for gram in g:
            seen[r.label, gram].append(i)
    return [r for i, r in enumerate(records) if find(i) == i]


# Used by build_pools. Splits each label separately so every pool keeps the label mix.
def split_pools(
    records: Sequence[Record], fractions: dict[str, float], seed: int
) -> dict[str, list[Record]]:
    rng = random.Random(seed)
    by_label: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        by_label[r.label].append(r)
    pools: dict[str, list[Record]] = {name: [] for name in POOLS}
    for label in sorted(by_label):
        group = by_label[label]
        rng.shuffle(group)
        start, cum = 0, 0.0
        for name in POOLS:
            cum += fractions[name]
            end = round(cum * len(group))
            pools[name] += group[start:end]
            start = end
    return pools


# Used by every stage that reads a pool.
def pool_path(config: Config, name: str) -> Path:
    return config.paths.data_dir / "pools" / f"{name}.jsonl"


# Entry point; run once per data_dir.
def build_pools(config: Config) -> dict[str, list[Record]]:
    records = collapse_near_duplicates(load_banking77(config.data), config.data.dedup_jaccard)
    pools = split_pools(records, config.data.pool_fractions, config.data.split_seed)
    for name, pool in pools.items():
        write_pool(pool_path(config, name), pool)
    return pools


def _word_trigrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < 3:
        return {tuple(words)}
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


# python -m dleak.data.banking77 configs/<name>.yaml
if __name__ == "__main__":
    for name, pool in build_pools(load_config(sys.argv[1])).items():
        print(f"{name}: {len(pool)} records")
