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
    parser.add_argument("--lr", type=float, default=None, help="Override PPO learning rate.")
    parser.add_argument("--ent_coef", type=float, default=None, help="Override PPO entropy coefficient.")
    parser.add_argument("--n_steps", type=int, default=None, help="Override PPO n_steps (rollout length).")
    parser.add_argument("--gamma", type=float, default=None, help="Override PPO discount factor.")
    parser.add_argument("--gae_lambda", type=float, default=None, help="Override PPO GAE lambda.")

    args = parser.parse_args()

    agent = Agent(
        name=args.name,
        map=args.map,
        override=(args.override or args.evaluate or args.visualize),
        lr=args.lr,
        ent_coef=args.ent_coef,
        n_steps=args.n_steps,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
    )
    if args.visualize:
        agent.visualize()
    elif args.evaluate:
        avg_reward = agent.evaluate(args.episodes)
        logger.info(f"Evaluated average reward over {args.episodes} episodes: {avg_reward:.3f}")
    elif args.train:
        agent.train()
    else:
        logger.error("Please specify an action: --visualize or --evaluate or --train")
    