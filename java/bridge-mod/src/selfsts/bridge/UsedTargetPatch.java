package selfsts.bridge;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.monsters.AbstractMonster;

/**
 * The monster each card the game uses is aimed at ({@code selfsts.played.targets}, version 22; {@link
 * Advisor#noteTarget}): {@code AbstractPlayer.useCard} is where every card of the card queue is used, with the queue
 * item's monster.
 */
@SpirePatch(clz = AbstractPlayer.class, method = "useCard")
public class UsedTargetPatch {
  public static void Prefix(AbstractPlayer __instance, AbstractCard c, AbstractMonster monster, int energyOnUse) {
    Advisor.noteTarget(monster);
  }
}
