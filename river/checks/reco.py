from __future__ import annotations

import random
from collections.abc import Hashable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from river.reco.base import Ranker


def check_reco_routine(ranker: Ranker) -> None:
    users = ["Tom", "Anna"]
    items: set[Hashable] = {"politics", "sports", "music", "food", "finance", "health", "camping"}

    def get_reward(user: str, item: Hashable) -> bool:
        if user == "Tom":
            return item in {"music", "politics"}
        return item in {"politics", "sports"}

    for i in range(100):
        user = random.choice(users)
        item = ranker.rank(user, items)[0]

        clicked = get_reward(user, item)

        ranker.learn_one(user, item, clicked)
