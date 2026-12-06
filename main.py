import logging

from agent.agent import run_conversation


def main():
    logging.basicConfig(level=logging.INFO)
    run_conversation()


if __name__ == "__main__":
    main()
