from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="XFMR_REC_", env_file=".env", extra="ignore"
    )

    # data
    movielens_1m_url: str = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
    data_dir: str = "data"

    # model
    pretrained_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    metric_name: str = "val/retrieval_normalized_dcg"
    metric_mode: str = "max"
    top_k: int = 20
    # token type (rating) for items without one; token type 0 is padding
    default_type_id: int = 5

    # serving
    lance_db_path: str = "lance_db"
    items_table_name: str = "items"
    users_table_name: str = "users"
    transformer_path: str = "transformer"

    @property
    def items_parquet(self) -> str:
        """Path to processed items parquet file."""
        return f"{self.data_dir}/ml-1m/items.parquet"

    @property
    def users_parquet(self) -> str:
        """Path to processed users parquet file."""
        return f"{self.data_dir}/ml-1m/users.parquet"

    @property
    def events_parquet(self) -> str:
        """Path to processed events parquet file."""
        return f"{self.data_dir}/ml-1m/events.parquet"


settings = Settings()
