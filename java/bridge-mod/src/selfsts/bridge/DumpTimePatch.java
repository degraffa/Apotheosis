package selfsts.bridge;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;

/**
 * How long CommunicationMod took to build its message of the game's state, the last time it did ({@code
 * selfsts.frames.dump}, version 22): the message is built in the game's own thread, inside a frame, so a build longer
 * than a frame of the display's refresh rate makes that frame late (ten times a second while the advisor polls).
 */
@SpirePatch(cls = "communicationmod.GameStateConverter", method = "getCommunicationState")
public class DumpTimePatch {
  private static long at;
  /** The last build's time in ms, and the longest since the message before the one being built. */
  static float last;
  static float max;

  public static void Prefix() {
    at = System.nanoTime();
  }

  public static void Postfix() {
    last = (System.nanoTime() - at) / 1.0e6F;
    max = Math.max(max, last);
  }
}
