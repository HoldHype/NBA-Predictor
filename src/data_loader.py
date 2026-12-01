import time
from pathlib import Path
import pandas as pd
import yaml
from nba_api.stats.endpoints import leaguegamefinder

def load_config(path: str = 'config.yaml') -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def fetch_games(config_path: str = "config.yaml") -> pd.DataFrame:
    cfg = load_config(config_path)["data"]
    output_path = Path(cfg["raw_path"])

    if output_path.exists():
        print("Проверка данных из локального кеша")
        return pd.read_parquet(output_path)

    frames = []
    for season in cfg["seasons"]:
        print(f"Скачиваем сезон {season}...")
        finder = leaguegamefinder.LeagueGameFinder(
            season_nullable=season,
            season_type_nullable=cfg["season_type"],
            league_id_nullable="00",
            timeout=cfg["timeout"],
        )
        df = finder.get_data_frames()[0]
        df["SEASON"] = season
        frames.append(df)
        time.sleep(cfg["request_delay"])

    raw_df = pd.concat(frames, ignore_index=True)

    is_home = raw_df["MATCHUP"].str.contains("vs.", regex=False)
    home_df = raw_df[is_home].copy()
    away_df = raw_df[~is_home].copy()

    games = pd.merge(
        home_df,
        away_df,
        on=["GAME_ID", "GAME_DATE", "SEASON"],
        suffixes=("_HOME", "_AWAY"),
    )
    games["HOME_WIN"] = (games["WL_HOME"] == "W").astype(int)
    games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
    games = games.sort_values("GAME_DATE").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        games.to_parquet(f, index=False)

    print(f"Сохранено матчей: {len(games)}")
    return games

if __name__ == "__main__":
    df = fetch_games()
    cols = ["GAME_DATE", "SEASON", "TEAM_ABBREVIATION_HOME", "TEAM_ABBREVIATION_AWAY", "PTS_HOME", "PTS_AWAY", "HOME_WIN"]
    print(df[cols].tail(5))