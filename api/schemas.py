"""Request schemas. Strict types (a string price is rejected, not converted) and extra fields ALLOWED here on purpose: the feature
builder owns the contract and rejects outcome-stage fields by name with an explanatory message (D-66), which a silent
`extra='ignore'` would hide and a generic `extra='forbid'` would explain poorly."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ItemIn(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow", json_schema_extra={"example": {
        "product_id": "<product id from the catalogue>", "seller_id": "<seller id>", "price": 119.8, "freight_value": 27.16, "order_item_id": 1}})
    product_id: str
    seller_id: str
    price: float | int = Field(..., description="Item price, > 0")
    freight_value: float | int = Field(..., description="Freight value, >= 0")
    order_item_id: int | None = Field(None, description="Position in the order (1-based); decides the primary item")
    seller_zip_code_prefix: str | None = Field(None, description="Only for a seller missing from the reference data")
    seller_state: str | None = Field(None, description="Only for a seller missing from the reference data")


class OrderIn(BaseModel):
    """A raw order AS PLACED. Outcome, approval, payment, promise and review fields are rejected (HTTP 422)."""
    model_config = ConfigDict(strict=True, extra="allow")
    order_id: str
    order_purchase_timestamp: str = Field(..., description="ISO timestamp, timezone-naive, in the development window (before 2018-06-01)", examples=["2018-02-03T19:12:42"])
    customer_zip_code_prefix: str = Field(..., description="5-digit STRING; leading zeros matter")
    customer_state: str = Field(..., description="2-letter upper-case state code")
    items: list[ItemIn] = Field(..., min_length=1)


class BatchOrdersIn(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    orders: list[OrderIn] = Field(..., min_length=1)


class SellerSegmentIn(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    sellers: list[dict] = Field(..., min_length=1, description="Seller profile rows: seller_id, delivered_orders and the 12 segmentation features")
    on_ineligible: Literal["reject", "exclude"] = Field("reject", description="reject: any seller with < 30 delivered orders makes the request fail (422). exclude: they are returned unscored")
