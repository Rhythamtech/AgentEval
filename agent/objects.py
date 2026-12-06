from pydantic import AliasChoices, BaseModel, Field


class Answer(BaseModel):
    answer: str = Field(..., description="The response or answer text.")
    conversation: bool = Field(
        default=True,
        description="Whether this response is part of an ongoing conversation.",
    )


class PurchaseItem(BaseModel):
    name: str = Field(..., description="The name of the purchased item to refund.")
    purchase_date: str | None = Field(
        default=None,
        description=(
            "Optional purchase date in YYYY-MM-DD format, used to disambiguate "
            "when the same product was purchased more than once."
        ),
    )


class RefundCalculationArgs(BaseModel):
    user_id: str
    requested_items: list[PurchaseItem] = Field(
        min_length=1,
        validation_alias=AliasChoices("requested_items", "items"),
        description="The requested purchases, in the order the customer named them.",
    )
