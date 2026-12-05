package selfsts.bridge;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.screens.select.HandCardSelectScreen;
import java.util.ArrayList;

/**
 * A card put back at a hand selection returns to the place it was picked from (version 20; the user, 2026-12-05: a
 * changed pick must not cost them the advisor).
 *
 * <p>The game puts it at the end of the hand ({@code HandCardSelectScreen.updateSelectedCards}: {@code
 * player.hand.addToTop}; so does {@code selectHoveredCard} with the card another one replaces where one card is
 * asked for), an order of the hand no engine input leads to: the simulator has no step for a card put back, so
 * after one the agent could follow the same card picked again and nothing else (seen in V2.3.4, 2026-12-04). With
 * the hand kept in the order it had when the selection opened, the game after any put-back is the selection with
 * that card not picked, a state the simulator knows, and the agent follows whatever is picked next
 * (python/sts_bridge/advisor.py, {@code Selection}).
 *
 * <p><b>This changes the game</b>, unlike the mod's other parts: where the card stands in the hand after a put-back.
 * Nothing else: no card is added, removed or changed, and a selection in which no card is put back plays as in
 * the unmodded game. {@code -Dselfsts.hand.order=vanilla} turns it off (the agent then marks the card to pick
 * again, the one pick it can follow).
 */
public class HandOrderPatch {
  public static final String PROPERTY = "selfsts.hand.order";
  private static final boolean ON = !"vanilla".equalsIgnoreCase(System.getProperty(PROPERTY, "kept"));

  /** Whether put-back cards return to their place ({@code selfsts.hand_order} in the state: the agent's cue). */
  public static boolean on() {
    return ON;
  }

  /** The selection's cards in the hand's order as it opened; null until a selection is seen with no card picked. */
  private static ArrayList<AbstractCard> order;

  /** A selection opens (every {@code open} runs {@code prep}; {@code reopen}, back from a peek, does not). */
  @SpirePatch(clz = HandCardSelectScreen.class, method = "prep")
  public static class Opened {
    public static void Prefix() {
      order = null;
    }
  }

  /** After the screen's own update, so that no state of the game shows the hand in the other order. */
  @SpirePatch(clz = HandCardSelectScreen.class, method = "update")
  public static class Updated {
    public static void Postfix(HandCardSelectScreen __instance) {
      if (ON) {
        try {
          keep(__instance);
        } catch (RuntimeException e) {  // the game plays on in its own order
          order = null;
        }
      }
    }
  }

  static void keep(HandCardSelectScreen screen) {
    AbstractPlayer p = AbstractDungeon.player;
    if (p == null || p.hand == null || screen.selectedCards == null) {
      order = null;
      return;
    }
    ArrayList<AbstractCard> hand = p.hand.group;
    ArrayList<AbstractCard> picked = screen.selectedCards.group;
    if (order == null || order.size() != hand.size() + picked.size() || !order.containsAll(hand) || !order.containsAll(picked)) {
      // Not the cards the order was taken of (or none taken yet): the hand's order is the selection's only while no
      // card is picked.
      order = picked.isEmpty() ? new ArrayList<>(hand) : null;
      return;
    }
    ArrayList<AbstractCard> want = new ArrayList<>(hand.size());
    for (AbstractCard c : order) {
      if (hand.contains(c)) {
        want.add(c);
      }
    }
    if (want.size() == hand.size() && !want.equals(hand)) {
      hand.clear();
      hand.addAll(want);
      p.hand.refreshHandLayout();
    }
  }
}
