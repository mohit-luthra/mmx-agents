from pydantic import BaseModel, ConfigDict


class Contract(BaseModel):
    """Base for all API contracts.

    Fields with defaults are always present in responses, so the OpenAPI output
    schema marks them required and the generated TypeScript types are exact.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)
