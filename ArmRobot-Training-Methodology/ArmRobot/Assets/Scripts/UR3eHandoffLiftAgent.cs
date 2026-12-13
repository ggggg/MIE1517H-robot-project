using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

public class UR3eHandoffLiftAgent : Agent
{
    internal UR3eAgent Arm { get; set; }

    public override void CollectObservations(VectorSensor sensor)
    {
        Arm.CollectObservations(sensor);
    }

    public override void WriteDiscreteActionMask(IDiscreteActionMask actionMask)
    {
        Arm.WriteDiscreteActionMask(actionMask);
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        Arm.ApplyHandoffLiftActions(actions);
    }
}
