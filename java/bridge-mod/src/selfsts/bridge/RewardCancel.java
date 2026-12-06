package selfsts.bridge;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import communicationmod.ChoiceScreenUtils;

/**
 * The cancel button of a reward screen, for CommunicationMod (version 25; a local addition, 2026-12-05).
 *
 * <p>A reward screen a relic opens (Orrery's five cards, Cauldron's potions, Tiny House's rewards) has no Proceed
 * button: the game shows its cancel button there ("Close"), which takes a shop's customer back to the shop.
 * CommunicationMod 1.2.1 knows no cancel on a reward screen (it lists {@code proceed}, whose button is hidden, and
 * refuses {@code return}), so a run the network plays stopped at the first such screen it wanted to leave: "the game
 * refused 'return'" (seed 5T at Ascension 20, floor 38: Orrery bought, two of its cards taken). A human's click on the
 * button was never the bridge's to send.
 *
 * <p>Two postfixes on CommunicationMod's own rules: the cancel command is available on a reward screen while the game
 * shows the cancel button ({@link Available}), and pressing it there clicks that button ({@link Press}: what
 * CommunicationMod does on the map, in the shop and on a grid). Nothing else changes: a fight's reward screen shows no
 * cancel button.
 */
public class RewardCancel {
  /** Whether the game shows its cancel button over a reward screen. */
  static boolean shown() {
    try {
      return AbstractDungeon.screen == AbstractDungeon.CurrentScreen.COMBAT_REWARD && AbstractDungeon.overlayMenu != null
          && AbstractDungeon.overlayMenu.cancelButton != null && !AbstractDungeon.overlayMenu.cancelButton.isHidden;
    } catch (RuntimeException e) {
      return false;
    }
  }

  @SpirePatch(cls = "communicationmod.ChoiceScreenUtils", method = "isCancelButtonAvailable",
      paramtypez = {ChoiceScreenUtils.ChoiceType.class})
  public static class Available {
    public static boolean Postfix(boolean __result, ChoiceScreenUtils.ChoiceType choiceType) {
      return __result || choiceType == ChoiceScreenUtils.ChoiceType.COMBAT_REWARD && shown();
    }
  }

  @SpirePatch(cls = "communicationmod.ChoiceScreenUtils", method = "pressCancelButton",
      paramtypez = {ChoiceScreenUtils.ChoiceType.class})
  public static class Press {
    public static void Postfix(ChoiceScreenUtils.ChoiceType choiceType) {
      if (choiceType == ChoiceScreenUtils.ChoiceType.COMBAT_REWARD && shown()) {
        AbstractDungeon.overlayMenu.cancelButton.hb.clicked = true;
      }
    }
  }
}
