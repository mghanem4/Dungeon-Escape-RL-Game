from models.ppo.raider_game.agent import Agent
from loguru import logger

def main():
    agent = Agent()
    agent.train()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--visualize", action="store_true", help="Run a rollout using a saved checkpoint.")
    parser.add_argument("-e", "--evaluate", action="store_true", help="Evaluate a saved checkpoint.")
    parser.add_argument("-t", "--train", action="store_true", help="Train the agent.")
    parser.add_argument("-m", "--map", type=str, default="nowalls", help="Name of map.")
    parser.add_argument("-n", "--name", type=str, default="untitled", help="Name of the trained model.")
    parser.add_argument("-o", "--override", action="store_true", help="Override existing checkpoint with the same name when training.")
    parser.add_argument("-eps","--episodes", type=int, default=100, help="Number of episodes for evaluation/training.")
    args = parser.parse_args()

    agent = Agent(name=args.name, map=args.map, override=(args.override or args.evaluate or args.visualize))
    if args.visualize:
        agent.visualize()
    elif args.evaluate:
        avg_reward = agent.evaluate(args.episodes)
        logger.info(f"Evaluated average reward over {args.episodes} episodes: {avg_reward:.3f}")
    elif args.train:
        agent.train()
    else:
        logger.error("Please specify an action: --visualize or --evaluate or --train")
    