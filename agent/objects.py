from pydantic import BaseModel, Field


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
