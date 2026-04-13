import atopsis_service
import config


def main():
    atopsis_service.atopsis_from_csv(
        mean_path=config.MEAN_PATH,
        std_path=config.STD_PATH,
        params_path=config.PARAMS_PATH,
        output_path=config.OUTPUT_PATH,
    )


if __name__ == "__main__":
    main()
