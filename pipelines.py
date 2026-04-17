# Define your item pipelines here
#
# Don't forget to add your pipeline to the ITEM_PIPELINES setting
# See: https://docs.scrapy.org/en/latest/topics/item-pipeline.html


# useful for handling different item types with a single interface
from itemadapter import ItemAdapter
from datetime import datetime
from typing import Any


from dataclasses import is_dataclass, asdict
from itemadapter import ItemAdapter
from datetime import datetime
from typing import Any


def recommendation_to_dict(rec: Any) -> dict:
    """
    Normalize InvestmentRecommendation-like objects to JSON-safe dicts.
    """
    if rec is None:
        return {}

    # NEW: if it's already a dict, just return it
    if isinstance(rec, dict):
        return rec

    # Dataclass instance
    if is_dataclass(rec):
        return asdict(rec)

    # Pydantic v2
    if hasattr(rec, "model_dump"):
        return rec.model_dump()

    # Pydantic v1
    if hasattr(rec, "dict"):
        return rec.dict()

    # Fallback: plain object with selected attrs
    data = {}
    for attr in ("action", "conviction", "score", "rationale", "horizon", "risk_flags"):
        if hasattr(rec, attr):
            data[attr] = getattr(rec, attr)

    if not data and hasattr(rec, "__dict__"):
        data = {k: v for k, v in rec.__dict__.items() if not k.startswith("_")}

    return data


class CIIntelligenceNormalizationPipeline:
    def process_item(self, item, spider):
        adapter = ItemAdapter(item)

        rec = adapter.get("investment_recommendation")
        adapter["investment_recommendation"] = recommendation_to_dict(rec)

        metadata = adapter.get("metadata") or {}
        metadata.setdefault("extraction_timestamp", datetime.utcnow().isoformat())
        adapter["metadata"] = metadata

        quality = adapter.get("quality") or {}
        levels = [
            "level_1_basic",
            "level_2_patterns",
            "level_3_contextual",
            "level_4_predictive",
            "level_5_prescriptive",
            "level_6_adaptive",
        ]
        filled_levels = sum(1 for lvl in levels if adapter.get(lvl))
        quality.setdefault("levels_filled", filled_levels)
        quality.setdefault("has_recommendation", bool(adapter["investment_recommendation"]))
        adapter["quality"] = quality

        return item

class StripRecommendationPipeline:
    """
    Last-line safety: ensure no non-JSON-safe InvestmentRecommendation objects
    leak into exported items.
    """

    def process_item(self, item, spider):
        adapter = ItemAdapter(item)
        rec = adapter.get("investment_recommendation")

        # If it's still a custom object, drop or stringify it
        if rec is not None and rec.__class__.__name__ == "InvestmentRecommendation":
            # Option A: drop the field completely
            # adapter.pop("investment_recommendation", None)

            # Option B: keep just a string / action for debugging
            adapter["investment_recommendation"] = getattr(rec, "action", str(rec))

        return item
