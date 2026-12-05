package selfsts.bridge;

import basemod.ReflectionHacks;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.events.AbstractImageEvent;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import com.megacrit.cardcrawl.ui.buttons.ProceedButton;
import com.megacrit.cardcrawl.vfx.AbstractGameEffect;
import com.megacrit.cardcrawl.vfx.FastCardObtainEffect;
import com.megacrit.cardcrawl.vfx.ObtainPotionEffect;
import com.megacrit.cardcrawl.vfx.cardManip.ShowCardAndObtainEffect;
import java.util.ArrayList;

/**
 * The Proceed button at once under an advisor's mark on it (the user, 2026-12-05: at a shop and a campfire the mark
 * came at once and the button a moment later). Called by {@link Advisor}'s resolution of a visible {@code proceed}
 * mark, each frame it is drawn there.
 *
 * <p>Why the button is late: once a room's phase is COMPLETE (a campfire's when its effect ends, after the heal or
 * the upgrade: {@code CampfireSleepEffect.update}, {@code CampfireSmithEffect.update} and the others under
 * vfx.campfire; a shop's from its constructor), {@code AbstractRoom.update}'s COMPLETE case waits for no screen up, an
 * empty action manager and no fade-out, then counts {@code rewardPopOutTimer} down from 1.0 s and only then calls
 * {@code proceedButton.show()}; and {@code ProceedButton.show} only sets the target of a slide in from 500 px off the
 * right edge ({@code update}: a lerp at 9/s, about 0.3 s), its hitbox (always at the shown place) taking hovers and
 * clicks only once the button is within 25 px of it. CommunicationMod offers {@code proceed} (the agent's mark) as
 * soon as the phase is COMPLETE ({@code ChoiceScreenUtils.isRestRoomProceedAvailable}; at a shop always), and its
 * own press shows the button and clicks the hitbox in one go, which is why autoplay never waits.
 *
 * <p>What is skipped: the 1.0 s timer (the button is shown when the game's own other conditions for showing it
 * hold, the very ones of the COMPLETE case) and the slide (the button is put where the slide ends). Neither guards
 * anything: the campfire's heal or upgrade lands before the phase is COMPLETE, and the timer counts no effect down.
 * What is not: those conditions themselves, and the effects that still change the run when they end (a card added
 * to the deck by {@code ShowCardAndObtainEffect} or {@code FastCardObtainEffect}, a potion by {@code
 * ObtainPotionEffect}): while one runs nothing here acts, so a quick Proceed and a map node never cut one off ({@code
 * nextRoomTransition} clears the effect lists; only {@code ObtainKeyEffect} survives it). The game's own clock and button decide in every other case: a hidden button the game would not
 * show yet stays hidden, and a button sliding out is left alone.
 *
 * <p>Writes the button's {@code current_x} (to its {@code target_x}) and calls its {@code show()}, by reflection where
 * the fields are private; a failure turns this off for the run (logged once), and the button then comes as in the
 * game.
 */
final class ProceedNow {
  private ProceedNow() {}

  private static boolean failed;

  static void now() {
    if (failed) {
      return;
    }
    try {
      ProceedButton b = AbstractDungeon.overlayMenu.proceedButton;
      if (b == null || obtaining()) {
        return;
      }
      if ((Boolean) ReflectionHacks.getPrivate(b, ProceedButton.class, "isHidden")) {
        if (!gameWouldShow()) {
          return;
        }
        b.show();
      }
      Object target = ReflectionHacks.getPrivate(b, ProceedButton.class, "target_x");
      ReflectionHacks.setPrivate(b, ProceedButton.class, "current_x", target);
    } catch (RuntimeException e) {
      failed = true;
      System.err.println("selfsts advisor: the Proceed button comes as in the game after " + e);
    }
  }

  /** {@code AbstractRoom.update}'s COMPLETE case's conditions for {@code proceedButton.show()}, less its timer. */
  private static boolean gameWouldShow() {
    AbstractRoom room = AbstractDungeon.getCurrRoom();
    if (room == null || room.phase != AbstractRoom.RoomPhase.COMPLETE || AbstractDungeon.isScreenUp
        || !AbstractDungeon.actionManager.isEmpty() || AbstractDungeon.isFadingOut) {
      return false;
    }
    return room.event == null || !(room.event instanceof AbstractImageEvent) && !room.event.hasFocus;
  }

  /** Whether an effect that changes the run at its end (class docs) is still under way. */
  private static boolean obtaining() {
    return obtaining(AbstractDungeon.effectList) || obtaining(AbstractDungeon.effectsQueue)
        || obtaining(AbstractDungeon.topLevelEffects) || obtaining(AbstractDungeon.topLevelEffectsQueue);
  }

  private static boolean obtaining(ArrayList<AbstractGameEffect> effects) {
    if (effects == null) {
      return false;
    }
    for (AbstractGameEffect e : effects) {
      if (!e.isDone && (e instanceof ShowCardAndObtainEffect || e instanceof FastCardObtainEffect
          || e instanceof ObtainPotionEffect)) {
        return true;
      }
    }
    return false;
  }
}
