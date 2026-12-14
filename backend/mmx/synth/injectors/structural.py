"""Problems that come from the company setup rather than file corruption; recorded, not injected."""

from mmx.synth.injectors import INJECTORS, InjectionContext


class _Recorded:
    def __init__(self, key: str, description: str, validator: str, record: dict) -> None:
        self.key, self.description, self.expected_validator, self._record = key, description, validator, record

    def apply(self, ctx: InjectionContext) -> dict:
        return dict(self._record)


INJECTORS.add("prelaunch_zeros", _Recorded("prelaunch_zeros", "Brand E rows are zero before launch (should be missing)", "prelaunch", {"file": "sales_E.csv", "brand": "E"}))
INJECTORS.add("umbrella_unallocated", _Recorded("umbrella_unallocated", "Umbrella festive TV booked to brand 'UMBRELLA'", "umbrella", {"file": "media_national.csv", "brand": "UMBRELLA"}))
INJECTORS.add("sparse_channel", _Recorded("sparse_channel", "Brand B influencer active in only a few weeks", "sparse_channel", {"brand": "B", "media": "INFLUENCER"}))
INJECTORS.add("zero_channel", _Recorded("zero_channel", "Brand C OTHER_ATL is all zeros", "zero_channel", {"brand": "C", "media": "OTHER_ATL"}))
